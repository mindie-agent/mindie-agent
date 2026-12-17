# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Deterministic <10ms zero-NPU, zero-torch-import Python environment selector.

[Invariants]
- Pure stdlib + coord.api constants; NEVER imports `torch` or `torch_npu` and NEVER touches NPU.
- Zero `ready-profile.json` legacy branches; zero fake `python3` wrapper or `sitecustomize.py`.
- Short-circuits MINDIE_PYTHON -> active VIRTUAL_ENV/CONDA_PREFIX -> up to 16 absolute-path-deduped
  system/conda candidates, reading `.dist-info/METADATA` directly (<10ms).
- Scoring tuple: `(has_torch_npu, has_framework_pkg, has_torch, version_tuple, is_usr_local_or_conda)`.
[Timeouts & Locks] Pure filesystem metadata scan (<10ms); zero blocking locks or subprocesses.
[Side-Effect Policy] Strictly read-only inspection; zero disk writes or network access.
"""

from __future__ import annotations

import ast
import base64
import glob
import logging
import os
import re
import sys
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mindie_agent.coord.api import FrameworkName

_LOGGER = logging.getLogger(__name__)

__all__ = (
    "DEFAULT_CANDIDATE_GLOBS",
    "PROTECTED_PIP_PACKAGES",
    "PythonCandidate",
    "PythonSelectionResult",
    "compute_build_jobs",
    "extract_pip_constraints",
    "is_valid_python_binary",
    "render_remote_python_selector_snippet",
    "select_python",
)

MAX_CANDIDATES: int = 16

DEFAULT_CANDIDATE_GLOBS: tuple[str, ...] = (
    "/usr/local/python*/bin/python3",
    "/opt/conda/envs/*/bin/python3",
    "/opt/conda/bin/python3",
    "/usr/local/bin/python3",
    "/usr/bin/python3",
)

PROTECTED_PIP_PACKAGES: tuple[str, ...] = (
    "torch",
    "torch-npu",
    "triton-ascend",
    "triton",
)

_FRAMEWORK_DIST_NAMES: dict[FrameworkName, frozenset[str]] = {
    "vllm-ascend": frozenset({"vllm-ascend", "vllm"}),
    "mindie": frozenset({"mindie", "mindie-llm", "atb-llm"}),
    "mindie-sd": frozenset({"mindie-sd", "mindiesd"}),
    "xllm": frozenset({"xllm"}),
    "generic": frozenset({"vllm-ascend", "vllm", "mindie", "mindie-llm", "mindie-sd", "xllm"}),
}

_PY_VER_DIR_RE = re.compile(r"^python(\d+)\.(\d+)$")
_PY_BIN_VER_RE = re.compile(r"python(\d+)\.(\d+)(?:\.\d+)?$")
_FAKE_WRAPPER_MARKERS: tuple[bytes, ...] = (
    b"mindie-fake-python",
    b"sitecustomize",
    b"rewrite -I",
)


_DC_SLOTS: dict[str, bool] = {"slots": True} if sys.version_info >= (3, 10) else {}


@dataclass(frozen=True, **_DC_SLOTS)
class PythonCandidate:
    """Scored Python interpreter candidate discovered without importing torch/torch_npu."""

    path: str
    realpath: str
    version_tuple: tuple[int, int]
    packages: tuple[tuple[str, str], ...]
    has_torch_npu: bool
    has_framework_pkg: bool
    has_torch: bool
    is_usr_local_or_conda: bool
    score: tuple[int, int, int, tuple[int, int], int]
    source: Literal["env_mindie_python", "active_venv", "active_conda", "scan"]

    def package_version(self, dist_name: str) -> str | None:
        norm = _normalize_dist_name(dist_name)
        for name, ver in self.packages:
            if name == norm:
                return ver
        return None


@dataclass(frozen=True, **_DC_SLOTS)
class PythonSelectionResult:
    """Result of deterministic zero-NPU Python environment selection."""

    status: Literal["selected", "unavailable"]
    selected: PythonCandidate | None
    candidates: tuple[PythonCandidate, ...]
    elapsed_ms: float
    pip_constraints: tuple[str, ...] = ()

    @property
    def selected_python(self) -> str | None:
        return self.selected.path if self.selected is not None else None


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _is_windowsapps_stub_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return "/microsoft/windowsapps/" in norm


def is_valid_python_binary(candidate: str | Path) -> bool:
    """Verify candidate exists, is executable, and is not a fake wrapper or WindowsApps stub."""
    path_str = str(candidate).strip()
    if not path_str or _is_windowsapps_stub_path(path_str):
        return False
    p = Path(path_str)
    try:
        if not p.is_file() or not os.access(p, os.X_OK):
            return False
        # Reject tiny fake PATH shims that rewrite -I -> -s or inject sitecustomize.
        with p.open("rb") as fh:
            head = fh.read(512)
        if not head:
            return False
        if head.startswith(b"#!"):
            lower_head = head.lower()
            if any(marker.lower() in lower_head for marker in _FAKE_WRAPPER_MARKERS):
                return False
        return True
    except TimeoutError:
        raise
    except OSError as exc:
        _LOGGER.warning("Cannot read Python executable %s: errno=%s", p, exc.errno)
        return False


def _discover_site_packages_and_version(python_path: Path) -> tuple[list[Path], tuple[int, int]]:
    """Locate site-packages dirs and infer Python (major, minor) purely from filesystem layout."""
    bin_dir = python_path.parent
    prefix = bin_dir.parent if bin_dir.name in ("bin", "Scripts") else bin_dir
    site_dirs: list[Path] = []
    version_tuple: tuple[int, int] = (3, 0)

    # Infer version from filename or symlink target first (e.g. python3.11).
    for probe_name in (python_path.name, Path(os.path.realpath(python_path)).name):
        m = _PY_BIN_VER_RE.search(probe_name)
        if m is not None:
            version_tuple = (int(m.group(1)), int(m.group(2)))
            break

    for lib_name in ("lib", "lib64", "Lib"):
        lib_dir = prefix / lib_name
        if not lib_dir.is_dir():
            continue
        direct_sp = lib_dir / "site-packages"
        if direct_sp.is_dir():
            site_dirs.append(direct_sp)
        with os.scandir(lib_dir) as entries:
            for entry in entries:
                if not entry.is_dir():
                    continue
                m = _PY_VER_DIR_RE.match(entry.name)
                if m is None:
                    continue
                found_ver = (int(m.group(1)), int(m.group(2)))
                if found_ver > version_tuple:
                    version_tuple = found_ver
                for sub in ("site-packages", "dist-packages"):
                    sp = Path(entry.path) / sub
                    if sp.is_dir():
                        site_dirs.append(sp)

    # Check Debian/Ubuntu /usr/lib/python3/dist-packages when prefix == /usr.
    if str(prefix) == "/usr":
        debian_dp = Path("/usr/lib/python3/dist-packages")
        if debian_dp.is_dir():
            site_dirs.append(debian_dp)

    return (site_dirs, version_tuple)


def _read_dist_info_pair(entry_path: str) -> tuple[str, str]:
    meta_path = Path(entry_path) / "METADATA"
    name = version = ""
    with meta_path.open("r", encoding="utf-8") as fh:
        for _ in range(40):
            line = fh.readline()
            if not line.strip():
                break
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Version:"):
                version = line.split(":", 1)[1].strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9.+!_-]*", version
    ):
        raise ValueError(f"{meta_path} has missing or malformed Name/Version headers")
    return (_normalize_dist_name(name), version)


def _scan_dist_info_metadata(site_dirs: Sequence[Path]) -> dict[str, str]:
    """Read package Name/Version from .dist-info/METADATA without importing any module."""
    packages: dict[str, str] = {}
    for sp in site_dirs:
        with os.scandir(sp) as entries:
            for entry in entries:
                if entry.name.endswith(".dist-info") and entry.is_dir():
                    name, version = _read_dist_info_pair(entry.path)
                    packages.setdefault(name, version)
    return packages


def _is_usr_local_or_conda_path(path_str: str) -> bool:
    norm = path_str.replace("\\", "/").lower()
    return (
        norm.startswith("/usr/local/")
        or "/conda/" in norm
        or "/miniconda" in norm
        or "/anaconda" in norm
        or "/envs/" in norm
    )


def _inspect_candidate(
    raw_path: str | Path,
    *,
    framework: FrameworkName,
    source: Literal["env_mindie_python", "active_venv", "active_conda", "scan"],
) -> PythonCandidate | None:
    if not is_valid_python_binary(raw_path):
        return None
    p = Path(os.path.abspath(raw_path))
    real = os.path.realpath(p)
    try:
        site_dirs, version_tuple = _discover_site_packages_and_version(p)
        pkgs = _scan_dist_info_metadata(site_dirs)
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _LOGGER.warning("Rejecting Python candidate %s: %s", p, exc)
        return None
    has_torch_npu = "torch-npu" in pkgs
    has_framework_pkg = any(name in pkgs for name in _FRAMEWORK_DIST_NAMES[framework])
    has_torch = "torch" in pkgs
    is_preferred_loc = _is_usr_local_or_conda_path(str(p)) or _is_usr_local_or_conda_path(real)
    score = (
        int(has_torch_npu),
        int(has_framework_pkg),
        int(has_torch),
        version_tuple,
        int(is_preferred_loc),
    )
    return PythonCandidate(
        path=str(p),
        realpath=real,
        version_tuple=version_tuple,
        packages=tuple(sorted(pkgs.items())),
        has_torch_npu=has_torch_npu,
        has_framework_pkg=has_framework_pkg,
        has_torch=has_torch,
        is_usr_local_or_conda=is_preferred_loc,
        score=score,
        source=source,
    )


def extract_pip_constraints(
    candidate: PythonCandidate,
    protected_packages: Sequence[str] = PROTECTED_PIP_PACKAGES,
) -> tuple[str, ...]:
    """Generate `pkg==version` pin lines for preinstalled Ascend stack packages."""
    lines: list[str] = []
    for pkg in protected_packages:
        ver = candidate.package_version(pkg)
        if ver:
            lines.append(f"{_normalize_dist_name(pkg)}=={ver}")
    return tuple(lines)


def _selected_result(cand: PythonCandidate, t0: float) -> PythonSelectionResult:
    return PythonSelectionResult(
        status="selected",
        selected=cand,
        candidates=(cand,),
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        pip_constraints=extract_pip_constraints(cand),
    )


def select_python(
    *,
    framework: FrameworkName = "generic",
    env: Mapping[str, str] | None = None,
    candidate_paths: Sequence[str | Path] | None = None,
    search_globs: Sequence[str] | None = None,
) -> PythonSelectionResult:
    """Deterministically select the best Python environment in <10ms without importing torch."""
    t0 = time.perf_counter()
    active_env = env if env is not None else os.environ

    # Priority 1: explicit MINDIE_PYTHON override (short-circuit when valid).
    mindie_py = active_env.get("MINDIE_PYTHON", "").strip()
    if mindie_py:
        cand = _inspect_candidate(mindie_py, framework=framework, source="env_mindie_python")
        if cand is not None:
            return _selected_result(cand, t0)

    # Priority 2: active VIRTUAL_ENV or CONDA_PREFIX (short-circuit when valid).
    for env_key, src_tag in (
        ("VIRTUAL_ENV", "active_venv"),
        ("CONDA_PREFIX", "active_conda"),
    ):
        prefix = active_env.get(env_key, "").strip()
        if not prefix:
            continue
        for rel in ("bin/python3", "bin/python", "Scripts/python.exe"):
            cand = _inspect_candidate(Path(prefix) / rel, framework=framework, source=src_tag)
            if cand is not None:
                return _selected_result(cand, t0)

    # Priority 3: deterministic candidate discovery deduplicated by absolute path (max 16).
    raw_paths: list[str] = []
    if candidate_paths is not None:
        raw_paths.extend(str(p) for p in candidate_paths)
    else:
        patterns = search_globs if search_globs is not None else DEFAULT_CANDIDATE_GLOBS
        for pat in patterns:
            raw_paths.extend(sorted(glob.glob(pat)))

    seen_paths: set[str] = set()
    scored: list[PythonCandidate] = []
    for raw in raw_paths:
        if len(scored) >= MAX_CANDIDATES:
            break
        path = os.path.abspath(raw)
        if path in seen_paths:
            continue
        seen_paths.add(path)
        cand = _inspect_candidate(path, framework=framework, source="scan")
        if cand is not None:
            scored.append(cand)

    scored.sort(key=lambda c: (c.score, c.path), reverse=True)
    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
    if not scored:
        return PythonSelectionResult(
            status="unavailable",
            selected=None,
            candidates=(),
            elapsed_ms=elapsed,
            pip_constraints=(),
        )
    best = scored[0]
    return PythonSelectionResult(
        status="selected",
        selected=best,
        candidates=tuple(scored),
        elapsed_ms=elapsed,
        pip_constraints=extract_pip_constraints(best),
    )


def _strip_docstrings_and_comments(source: bytes) -> bytes:
    """Compact selector source via stdlib AST so the remote script stays well under 10 KiB."""
    tree = ast.parse(source.decode("utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
            if not node.body:
                node.body.append(ast.Pass())
    return ast.unparse(tree).encode("utf-8")


def render_remote_python_selector_snippet(framework: FrameworkName = "generic") -> str:
    """Run the canonical selector in the container's stdlib-only interpreter."""
    # Only the preceding interpreter selection code is needed inside the container.
    source, marker, _ = Path(__file__).read_bytes().partition(
        b"\ndef _strip_docstrings_and_comments("
    )
    if not marker:
        raise RuntimeError("Canonical interpreter selector source is missing")
    packed = base64.b85encode(zlib.compress(_strip_docstrings_and_comments(source), 9))
    return (
        "import base64, sys, zlib\n"
        f"exec(compile(zlib.decompress(base64.b85decode({packed!r})), '<python-selector>', 'exec'))\n"
        f"selection = select_python(framework={framework!r})\n"
        "if selection.selected_python is None:\n"
        "    sys.exit('No Python interpreter qualified; inspect candidate metadata diagnostics.')\n"
        "print(selection.selected_python)\n"
    )


_COMPILE_MIB = 1024 * 1024


def _read(path: Path) -> str:
    return path.read_text(encoding="ascii").strip()


def _unsigned(value: str, field: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{field} must contain a nonnegative integer")
    return int(value)


def _cgroup_paths(proc_root: Path, cgroup_root: Path) -> tuple[Path, ...]:
    groups = [line[3:] for line in _read(proc_root / "self/cgroup").splitlines()
              if line.startswith("0::")]
    if len(groups) != 1:
        raise ValueError("Expected one unified cgroup v2 membership")
    relative = Path(groups[0])
    if not relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid unified cgroup v2 membership")
    group = cgroup_root.joinpath(*relative.parts[1:])
    return (group, *group.parents[:len(relative.parts) - 1])


def _apply_cgroup_v1(
    proc_root: Path, cgroup_root: Path, memory_mb: int, cores: float, host_ram_bytes: int | None
) -> tuple[int, float]:
    ctrls: dict[str, Path] = {}
    for line in _read(proc_root / "self/cgroup").splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[1]:
            rel = Path(parts[2])
            if not rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Invalid cgroup v1 membership")
            for name in parts[1].split(","):
                if name in ("memory", "cpu"):
                    ctrls[name] = rel
    if "memory" not in ctrls or "cpu" not in ctrls:
        raise ValueError("Expected cgroup v2 or v1 memory and cpu controllers")

    def _paths(ctrl: str, marker: str) -> tuple[Path, ...]:
        croot = cgroup_root / ctrl
        if not croot.is_dir():
            croot = next((e for e in cgroup_root.iterdir() if ctrl in e.name.split(",") and e.is_dir()), croot)
        rel = ctrls[ctrl]
        grp = croot.joinpath(*rel.parts[1:])
        return (croot,) if not grp.exists() and (croot / marker).is_file() else (grp, *grp.parents[:len(rel.parts) - 1])

    for grp in _paths("memory", "memory.limit_in_bytes"):
        lim = _unsigned(_read(grp / "memory.limit_in_bytes"), "memory.limit_in_bytes")
        if lim < (1 << 62) and (host_ram_bytes is None or lim < host_ram_bytes):
            usage = _unsigned(_read(grp / "memory.usage_in_bytes"), "memory.usage_in_bytes")
            memory_mb = min(memory_mb, max(0, (lim * 9 // 10 - usage) // _COMPILE_MIB))
    for grp in _paths("cpu", "cpu.cfs_quota_us"):
        raw_q, period = _read(grp / "cpu.cfs_quota_us"), _unsigned(_read(grp / "cpu.cfs_period_us"), "cpu.cfs_period_us")
        if period == 0:
            raise ValueError("cpu.cfs_period_us must be positive")
        if raw_q != "-1":
            q_us = _unsigned(raw_q, "cpu.cfs_quota_us")
            if q_us == 0:
                raise ValueError("cpu.cfs_quota_us must be positive")
            cores = min(cores, q_us / period)
    return memory_mb, cores


def _is_kernel_cgroup_root(proc_root: Path, cgroup_root: Path) -> bool:
    """Confirm the cgroup v2 kernel root, where per-group quota files do not apply."""
    for line in _read(proc_root / "self/mountinfo").splitlines():
        fields = line.split()
        if (
            len(fields) >= 10
            and fields[3] == "/"
            and fields[4] == cgroup_root.as_posix()
            and line.partition(" - ")[2].split()[:1] == ["cgroup2"]
        ):
            if not {"cpu", "memory"} <= set(_read(cgroup_root / "cgroup.controllers").split()):
                return False
            # cgroup.type and the quota files exist only on non-root groups.
            for name in ("cgroup.type", "memory.max", "cpu.max"):
                try:
                    (cgroup_root / name).stat()
                except FileNotFoundError:
                    continue
                return False
            return True
    return False


def _memory_headroom(limit: str, current: str) -> int:
    return max(0, (_unsigned(limit, "memory.max") * 9 // 10
                   - _unsigned(current, "memory.current")) // _COMPILE_MIB)


def _cpu_quota(value: str, cores: float) -> float:
    fields = value.split()
    if len(fields) != 2:
        raise ValueError("cpu.max must contain a quota and period")
    quota, raw_period = fields
    period = _unsigned(raw_period, "cpu.max period")
    if period == 0:
        raise ValueError("cpu.max period must be positive")
    if quota == "max":
        return cores
    quota_us = _unsigned(quota, "cpu.max quota")
    if quota_us == 0:
        raise ValueError("cpu.max quota must be positive")
    return min(cores, quota_us / period)


def compute_build_jobs(
    requested_slots: int = 1,
    max_slots: int | None = None,
    *,
    meminfo_text: str | None = None,
    cgroup_memory_max: str | None = None,
    cgroup_memory_current: str | None = None,
    cgroup_cpu_max: str | None = None,
    cpu_count: int | None = None,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> dict[str, int | float]:
    """Read Linux memory and cgroup v2 limits, then size workers at 2048 MiB each."""
    from mindie_agent.coord.api import COMPILE_MEMORY_PER_WORKER_MB, DEFAULT_MAX_COMPILE_SLOTS
    from mindie_agent.core.outcome import PreconditionError

    if max_slots is None:
        max_slots = DEFAULT_MAX_COMPILE_SLOTS
    if not 1 <= requested_slots <= max_slots:
        raise ValueError(f"requested_slots must be in [1, {max_slots}], got {requested_slots}")

    try:
        meminfo = _read(proc_root / "meminfo") if meminfo_text is None else meminfo_text
        matches = re.findall(r"^MemAvailable:[ \t]+([0-9]+)[ \t]+kB[ \t]*$", meminfo, re.M)
        if len(matches) != 1:
            raise ValueError("Expected one valid MemAvailable reading in /proc/meminfo")
        memory_mb = int(matches[0]) // 1024
        count = os.cpu_count() if cpu_count is None else cpu_count
        if count is None or count <= 0:
            raise ValueError("CPU count is unavailable")
        cores = float(count)

        if cgroup_memory_max is not None and cgroup_cpu_max is not None:
            limit = cgroup_memory_max.strip()
            if limit != "max":
                if cgroup_memory_current is None:
                    raise ValueError("A finite memory.max requires memory.current")
                memory_mb = min(memory_mb, _memory_headroom(limit, cgroup_memory_current.strip()))
            cores = _cpu_quota(cgroup_cpu_max, cores)
        elif any(value is not None for value in (cgroup_memory_max, cgroup_memory_current, cgroup_cpu_max)):
            raise ValueError("Both memory.max and cpu.max observations are required")
        else:
            total_m = re.findall(r"^MemTotal:[ \t]+([0-9]+)[ \t]+kB[ \t]*$", meminfo, re.M)
            host_ram_bytes = int(total_m[0]) * 1024 if len(total_m) == 1 else None
            try:
                v2_groups = _cgroup_paths(proc_root, cgroup_root)
                v2_mem, v2_cores = memory_mb, cores
                for group in v2_groups:
                    try:
                        limit = _read(group / "memory.max")
                        quota = _read(group / "cpu.max")
                    except FileNotFoundError:
                        if group == cgroup_root and _is_kernel_cgroup_root(proc_root, cgroup_root):
                            continue
                        raise
                    if limit != "max":
                        v2_mem = min(
                            v2_mem, _memory_headroom(limit, _read(group / "memory.current"))
                        )
                    v2_cores = _cpu_quota(quota, v2_cores)
                memory_mb, cores = v2_mem, v2_cores
            except (ValueError, FileNotFoundError):
                memory_mb, cores = _apply_cgroup_v1(
                    proc_root, cgroup_root, memory_mb, cores, host_ram_bytes
                )
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PreconditionError(
            "compile_budget_unavailable",
            f"Cannot establish Linux compile capacity: {exc}",
            "Check MemAvailable and readable cgroup v2 memory and CPU limits.",
        ) from exc

    workers = min(int(cores), memory_mb // COMPILE_MEMORY_PER_WORKER_MB)
    return {
        "memory_limit_mb": memory_mb,
        "cpu_quota_cores": round(cores, 2),
        "total_workers": workers,
        "jobs_per_slot": workers // (max_slots if workers >= max_slots else requested_slots),
    }
