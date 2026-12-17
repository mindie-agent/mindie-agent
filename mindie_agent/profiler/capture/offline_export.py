# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Export raw Ascend profiler captures using the installed vendor tools.

[Role]
  Classify unparsed PyTorch and standalone CANN trace directories and export
  them locally.

[Invariants]
  Discovery skips symlinks and limits the number of visited directories.
  Each exporter must complete successfully and produce a recognized artifact.

[Timeouts & Locks]
  Each rank has its own managed process deadline. No locks are held.

[Side-Effect Policy]
  Discovery is read-only. Vendor exporters write into the raw capture tree.
  Stale SQLite sidecars may be removed inside vendor output directories.
  PyTorch is imported only in the owned child process.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path
from stat import S_ISREG
from typing import Any

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import (
    CancellationToken,
    ProcessSpec,
    new_cancellation_token,
    run_owned,
)

from ..sources.errors import ProfilerError, ProfilerUsageError

DEFAULT_EXPORT_TIMEOUT_S = 120.0
_MAX_DIRS = 4096
_EXPORT_ERROR_TAIL = 640  # Leave space for the tool and rank path in the bounded child error.
_OUTPUT_DIRS = ("ASCEND_PROFILER_OUTPUT", "mindstudio_profiler_output")
_ARTIFACT_PATTERNS = {
    "csv": ("kernel_details.csv*", "op_summary_*.csv", "task_time_*.csv"),
    "db": ("ascend_pytorch_profiler*.db", "msprof_*.db"),
    "trace_view": ("trace_view*.json",),
}
_SQLITE_JOURNAL_SUFFIXES = (".db-journal", ".db-wal", ".db-shm")

_ANALYSE = """
import sys
from importlib import import_module

module = import_module("torch_npu.profiler.profiler")
analyse = getattr(module, "analyse", None)
if not callable(analyse):
    raise RuntimeError("torch_npu.profiler.profiler.analyse is unavailable")
analyse(profiler_path=sys.argv[1], max_process_number=int(sys.argv[2]), export_type=sys.argv[3:])
"""


def _output_files(output: Path) -> dict[Path, int]:
    if output.is_symlink():
        raise ProfilerUsageError(f"offline export output directory is a symlink: {output}")
    files: dict[Path, int] = {}
    try:
        for entry in output.iterdir():
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if S_ISREG(info.st_mode):
                files[entry] = info.st_size
    except FileNotFoundError:
        # The vendor output directory is optional until the exporter creates it.
        pass
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerUsageError(f"cannot inspect offline export output {output}: {exc}") from exc
    return files


def _artifact_coverage(directory: Path) -> dict[str, bool]:
    names = [
        entry.name for output in _OUTPUT_DIRS
        for entry, size in _output_files(directory / output).items() if size > 0
    ]
    return {
        kind: any(fnmatchcase(name, pattern) for name in names for pattern in patterns)
        for kind, patterns in _ARTIFACT_PATTERNS.items()
    }


def _clean_stale_journals(output: Path, *, after_failure: bool = False) -> bool:
    """Remove stale sidecars (and poisoned failed DBs) and tell whether output has no protected DB."""
    files = _output_files(output)
    if not after_failure and any(entry.suffix == ".db" and size > 0 for entry, size in files.items()):
        return False
    hot_dbs = {
        entry for entry, size in files.items()
        if entry.suffix == ".db" and (
            size == 0 or any(entry.with_suffix(suffix) in files for suffix in _SQLITE_JOURNAL_SUFFIXES)
        )
    }
    protected_dbs = {
        entry for entry, size in files.items()
        if after_failure and entry.suffix == ".db" and size > 0 and entry not in hot_dbs
    }
    try:
        for entry in files:
            if entry.name.endswith(_SQLITE_JOURNAL_SUFFIXES) or (after_failure and entry in hot_dbs):
                entry.unlink(missing_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        raise ProfilerError(f"cannot remove stale SQLite journals in {output}: {exc}") from exc
    return not protected_dbs


def _walk_error(exc: OSError) -> None:
    if isinstance(exc, TimeoutError):
        raise exc
    raise ProfilerUsageError(f"cannot walk raw profiling directory: {exc}") from exc


def _discover_trace_dirs(root: str | Path) -> tuple[dict[str, list[Path]], dict[str, dict[str, bool]]]:
    root_path = Path(root).expanduser()
    if root_path.is_symlink() or not root_path.is_dir():
        raise ProfilerUsageError(f"offline export requires a directory: {root_path}")
    root_path = root_path.resolve()
    found: dict[str, list[Path]] = {"ascend_pt": [], "prof": []}
    coverage_by_dir: dict[str, dict[str, bool]] = {}
    for index, (current, dirs, _) in enumerate(
        os.walk(root_path, followlinks=False, onerror=_walk_error), start=1,
    ):
        if index > _MAX_DIRS:
            raise ProfilerUsageError(f"raw trace discovery exceeded {_MAX_DIRS} directories under {root_path}")
        directory = Path(current)
        dirs[:] = sorted(name for name in dirs if not (directory / name).is_symlink())
        has_prof = any(name.startswith("PROF_") for name in dirs)
        has_payload = has_prof or "FRAMEWORK" in dirs or "host" in dirs or any(
            name.startswith("device_") for name in dirs
        )
        has_cann_payload = (
            ("host" in dirs or any(name.startswith("device_") for name in dirs))
            and not has_prof
            and not any(name.endswith("_ascend_pt") for name in dirs)
        )
        if (directory.name.endswith("_ascend_pt") and has_payload) or ("FRAMEWORK" in dirs and has_prof):
            kind = "ascend_pt"
        elif directory.name.startswith("PROF_") and has_cann_payload:
            kind = "prof"
        else:
            kind = None
        if kind is None and not any(name in dirs for name in _OUTPUT_DIRS):
            continue
        coverage = _artifact_coverage(directory)
        has_artifacts = any(coverage.values())
        if kind is not None or has_artifacts:
            coverage_by_dir[str(directory)] = coverage
        if kind is not None:
            if not has_artifacts:
                found[kind].append(directory)
            # Nested CANN payloads belong to the enclosing capture.
            dirs.clear()
    return found, coverage_by_dir


def find_unparsed_raw_trace_dirs(root: str | Path) -> dict[str, list[Path]]:
    """Return absolute paths grouped by the exporter that owns each capture."""
    found, _ = _discover_trace_dirs(root)
    return found


def _export_directory(
    argv: tuple[str, ...],
    directory: Path,
    kind: str,
    timeout_s: float,
    env: tuple[tuple[str, str], ...],
    cancel_token: CancellationToken,
) -> dict[str, bool]:
    tool = "torch_npu.profiler.profiler.analyse" if kind == "ascend_pt" else "msprof --export=on"
    # A pre-existing database may need its journals to be read or recovered.
    cleanup_outputs = []
    for name in _OUTPUT_DIRS:
        output = directory / name
        if _clean_stale_journals(output):
            cleanup_outputs.append(output)
    try:
        try:
            result = run_owned(ProcessSpec(
                argv=argv, deadline=Deadline.from_timeout(timeout_s), env_overrides=env,
                max_capture_bytes=64 * 1024, cancel_token=cancel_token,
            ))
        except TimeoutError:
            raise
        except OSError as exc:
            raise ProfilerError(f"could not run {tool} for {directory}: {exc}") from exc
        if result.timed_out:
            raise ProfilerError(f"{tool} timed out for {directory}")
        if result.cancelled:
            raise ProfilerError(f"{tool} cancelled for {directory}")
        if result.exit_code == 0:
            coverage = _artifact_coverage(directory)
            if any(coverage.values()):
                return coverage
        failure = f"failed (exit {result.exit_code})" if result.exit_code != 0 else "produced no parsed artifacts"
        detail = (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()[-_EXPORT_ERROR_TAIL:]
        message = f"{tool} {failure} for {directory}"
        raise ProfilerError(f"{message}: {detail}" if detail else message)
    except BaseException as exc:
        for output in cleanup_outputs:
            try:
                _clean_stale_journals(output, after_failure=True)
            except TimeoutError:
                raise
            except (OSError, ProfilerError) as cleanup_error:
                logging.getLogger(__name__).warning("SQLite journal cleanup failed for %s: %s", output, cleanup_error)
                exc.add_note(f"SQLite journal cleanup failed for {output}: {cleanup_error}")
        raise


def _export_targets(
    targets: list[tuple[Path, str, tuple[str, ...]]],
    timeout_s: float,
    env: tuple[tuple[str, str], ...],
    jobs: int,
) -> dict[str, dict[str, bool]]:
    cancel_token = new_cancellation_token()
    coverage_by_dir: dict[str, dict[str, bool]] = {}
    queued = iter(targets)
    executor = ThreadPoolExecutor(max_workers=jobs)
    pending: dict[Future[dict[str, bool]], str] = {}

    def submit_next(count: int) -> None:
        for directory, kind, argv in islice(queued, count):
            future = executor.submit(_export_directory, argv, directory, kind, timeout_s, env, cancel_token)
            pending[future] = str(directory)

    try:
        # Keep undispatched ranks out of the executor queue until a worker succeeds.
        submit_next(min(jobs, len(targets)))
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                coverage_by_dir[pending.pop(future)] = future.result()
            submit_next(len(done))
    except BaseException:
        cancel_token.cancel("offline export batch interrupted")
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return coverage_by_dir


def export_raw_trace_dirs(
    root: str | Path,
    *,
    timeout_s: float = DEFAULT_EXPORT_TIMEOUT_S,
    max_process_number: int = 4,
    jobs: int | None = None,
    db_only: bool = False,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Export unparsed captures in parallel and report artifacts for every discovered rank."""
    from .cann_abi import build_cann_runtime_env, discover_cann9, resolve_msprof

    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ProfilerUsageError("offline export timeout_s must be finite and positive")
    if isinstance(max_process_number, bool) or not isinstance(max_process_number, int) or max_process_number < 1:
        raise ProfilerUsageError("max_process_number must be a positive integer")
    if jobs is not None and (isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1):
        raise ProfilerUsageError("jobs must be a positive integer")
    found, coverage_by_dir = _discover_trace_dirs(root)
    if db_only and found["prof"]:
        raise ProfilerUsageError("--db-only requires torch_npu captures. Use the matching msprof for standalone PROF_*.")
    if db_only and any(not coverage["db"] and any(coverage.values()) for coverage in coverage_by_dir.values()):
        raise ProfilerUsageError("Existing non-DB outputs found. Select a raw torch_npu directory or an existing DB.")
    targets = []
    if any(found.values()):
        try:
            install = discover_cann9()
        except ProfilerUsageError as exc:
            if cpu_only:
                raise ProfilerUsageError(f"--cpu-only requires the CANN development toolkit: {exc}") from exc
            logging.getLogger(__name__).info(
                "Using the configured vendor environment after CANN discovery failed: %s", exc,
            )
            install = None
        runtime = build_cann_runtime_env(install, cpu_only=cpu_only) if install is not None else {}
        env = tuple(runtime.items())
        formats = ("db",) if db_only else ("text", "db")
        targets.extend(
            (directory, "ascend_pt", (sys.executable, "-c", _ANALYSE, str(directory), str(max_process_number), *formats))
            for directory in found["ascend_pt"]
        )
        if found["prof"]:
            msprof = resolve_msprof(install)
            if msprof is None:
                raise ProfilerUsageError(
                    "msprof is required for standalone PROF_* export; install CANN or add msprof to PATH"
                )
            targets.extend(
                (directory, "prof", (msprof, "--export=on", f"--output={directory}"))
                for directory in found["prof"]
            )
        workers = max(1, min(jobs, len(targets), 64)) if jobs is not None else max(1, min(len(targets), max_process_number, 64))
        coverage_by_dir.update(_export_targets(targets, timeout_s, env, workers))
    if db_only and (not coverage_by_dir or not all(row["db"] for row in coverage_by_dir.values())):
        raise ProfilerError("No complete set of torch_npu profiling DBs found after --db-only export")

    return {
        "offline_exported_dirs": [str(directory) for directory, _, _ in targets],
        "coverage_by_dir": coverage_by_dir,
        "csv_dir_count": sum(coverage["csv"] for coverage in coverage_by_dir.values()),
        "db_dir_count": sum(coverage["db"] for coverage in coverage_by_dir.values()),
        "trace_view_dir_count": sum(coverage["trace_view"] for coverage in coverage_by_dir.values()),
        "missing_csv_dirs": [directory for directory, coverage in coverage_by_dir.items() if not coverage["csv"]],
    }
