# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine-agnostic build & ctypes loader for the packaged Direct-ELF ACL launcher."""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned

NATIVE_SOURCE_NAMES: tuple[str, ...] = (
    "acl_graph_elf_launcher.cpp",
    "cycle_timer.hpp",
    "a5_tile_primitives.hpp",
    "schedule_skeletons.hpp",
)


def native_source_dir() -> Path:
    """Return the packaged clean-room Mulan PSL v2 native source directory."""
    return Path(__file__).resolve().parents[1] / "native"


def packaged_native_sources() -> tuple[Path, ...]:
    """Return verified packaged native template paths inside mindie_agent/kernel/native/."""
    root = native_source_dir()
    paths = tuple(root / name for name in NATIVE_SOURCE_NAMES)
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing packaged native kernel sources: {missing}")
    return paths


@dataclass(frozen=True, slots=True)
class LauncherBuildResult:
    library_path: Path
    source_sha256: str
    library_sha256: str
    compiler: str
    cache_hit: bool


def compile_native_launcher(
    output_dir: Path,
    *,
    compiler: str = "g++",
    timeout_s: float = 60.0,
) -> LauncherBuildResult:
    """Compile acl_graph_elf_launcher.cpp on the target host into a cache-keyed shared library."""
    source = native_source_dir() / "acl_graph_elf_launcher.cpp"
    if not source.is_file():
        raise FileNotFoundError(f"missing packaged launcher source: {source}")
    src_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    lib_path = output_dir / f"libmindie_acl_elf_{src_sha[:16]}.so"
    if lib_path.is_file():
        return LauncherBuildResult(
            lib_path, src_sha, hashlib.sha256(lib_path.read_bytes()).hexdigest(), compiler, True,
        )
    resolved_cc = shutil.which(compiler)
    if not resolved_cc:
        raise FileNotFoundError(f"C++ compiler not found on target host: {compiler}")
    stage = output_dir / f".tmp_{src_sha[:16]}.so"
    argv = (
        resolved_cc, "-O2", "-std=c++17", "-shared", "-fPIC",
        "-I", str(native_source_dir()),
        str(source), "-ldl", "-o", str(stage),
    )
    proc = run_owned(ProcessSpec(argv, Deadline.from_timeout(timeout_s), cwd=output_dir))
    if proc.exit_code != 0 or not stage.is_file():
        stage.unlink(missing_ok=True)
        err_text = proc.stderr[-2048:].decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else str(proc.stderr)[-2048:]
        raise RuntimeError(f"failed to compile native launcher ({proc.exit_code}): {err_text}")
    stage.replace(lib_path)
    return LauncherBuildResult(
        lib_path, src_sha, hashlib.sha256(lib_path.read_bytes()).hexdigest(), resolved_cc, False,
    )
