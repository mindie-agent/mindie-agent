# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded multi-core MapReduce worker governance for deployment sweeps and solvers.

[Role] Resolve effective worker concurrency from ``MINDIE_GRANTED_WORKERS`` or
  explicit ``granted_workers`` parameters (clamped to ``[1, 64]`` with
  automatic test-isolation clamping to ``1`` under ``pytest`` / ``pytest-xdist``),
  and execute deterministic, order-preserving parallel Map steps over a single
  flat ``ProcessPoolExecutor`` with guaranteed process-reaping shutdown.
[Invariants]
  * ``resolve_granted_workers()`` always returns an integer in ``[1, 64]``.
  * Whenever ``PYTEST_CURRENT_TEST`` or ``PYTEST_XDIST_WORKER`` is set and
    ``granted_workers`` was NOT explicitly passed, effective workers clamp to
    ``1`` so ``pytest-xdist`` shards never oversubscribe host cores.
  * Child workers pin ``MINDIE_GRANTED_WORKERS=1`` so nested pools never spawn
    (Principle 18: one flat pool per workflow).
  * ``map_ordered`` preserves exact input index order so downstream Reduce
    stages are bit-for-bit identical across ``workers=1`` and ``workers=N``.
[Timeouts & Locks] Uses ``fork`` only on single-threaded Linux processes and
  ``spawn`` elsewhere; unconditionally executes
  ``shutdown(wait=True, cancel_futures=True)`` on pool exit so zero zombie
  worker processes remain.
[Side-Effect Policy] Pure in-memory worker orchestration; mutates only the
  child worker process's own ``MINDIE_GRANTED_WORKERS`` environment variable.
"""
from __future__ import annotations

import ctypes
import multiprocessing
import os
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.common import ModelingError

#: Environment variable populated by ``mindie-harness`` remote/local resource governors.
GRANTED_WORKERS_ENV = "MINDIE_GRANTED_WORKERS"
#: Hard lower and upper bounds on MapReduce worker pool fan-out.
MIN_GRANTED_WORKERS = 1
MAX_GRANTED_WORKERS = 64
_PYTEST_GUARD_ENV_KEYS = ("PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER")

_T = TypeVar("_T")
_R = TypeVar("_R")


def _clamp_workers(raw_value: int) -> int:
    return max(MIN_GRANTED_WORKERS, min(MAX_GRANTED_WORKERS, int(raw_value)))


def resolve_granted_workers(
    granted_workers: int | None = None,
    *,
    task_count: int | None = None,
) -> int:
    """Resolve effective MapReduce worker count clamped to ``[1, 64]``.

    When ``granted_workers`` is ``None`` and ``PYTEST_CURRENT_TEST`` or
    ``PYTEST_XDIST_WORKER`` is set, this automatically clamps to ``1`` to
    prevent ``pytest-xdist`` core oversubscription while still honoring
    explicit ``granted_workers=N`` calls in determinism tests.
    """
    if granted_workers is not None:
        if isinstance(granted_workers, bool) or not isinstance(granted_workers, int):
            raise ModelingError(f"invalid_granted_workers:{granted_workers!r}")
        effective = _clamp_workers(granted_workers)
    elif any(os.environ.get(key) for key in _PYTEST_GUARD_ENV_KEYS):
        effective = MIN_GRANTED_WORKERS
    else:
        raw_env = os.environ.get(GRANTED_WORKERS_ENV)
        if raw_env is None or not str(raw_env).strip():
            effective = MIN_GRANTED_WORKERS
        else:
            try:
                parsed = int(str(raw_env).strip())
            except ValueError:
                parsed = MIN_GRANTED_WORKERS
            effective = _clamp_workers(parsed)

    if task_count is not None:
        return min(effective, max(MIN_GRANTED_WORKERS, int(task_count)))
    return effective


def _select_mp_context() -> multiprocessing.context.BaseContext:
    """Choose ``fork`` on single-threaded Linux for COW sharing, ``spawn`` otherwise."""
    if sys.platform.startswith("linux") and threading.active_count() == 1:
        return multiprocessing.get_context("fork")
    return multiprocessing.get_context("spawn")


def _mapreduce_worker_init() -> None:
    """Pin child worker env to 1 worker so nested MapReduce pools never spawn."""
    os.environ[GRANTED_WORKERS_ENV] = str(MIN_GRANTED_WORKERS)


class BoundedMapPool:
    """Single flat lazy ``ProcessPoolExecutor`` with guaranteed zombie-free shutdown."""

    __slots__ = ("_effective_workers", "_has_task_bound", "_pool")

    def __init__(
        self,
        *,
        granted_workers: int | None = None,
        max_tasks: int | None = None,
    ) -> None:
        self._has_task_bound = max_tasks is not None
        self._effective_workers = resolve_granted_workers(
            granted_workers, task_count=max_tasks,
        )
        self._pool: ProcessPoolExecutor | None = None

    @property
    def effective_workers(self) -> int:
        return self._effective_workers

    def __enter__(self) -> BoundedMapPool:
        return self

    def _ensure_pool(self, batch_len: int) -> ProcessPoolExecutor:
        if self._pool is None:
            workers = (
                self._effective_workers
                if self._has_task_bound
                else min(self._effective_workers, max(MIN_GRANTED_WORKERS, int(batch_len)))
            )
            self._pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=_select_mp_context(),
                initializer=_mapreduce_worker_init,
            )
        return self._pool

    def map_ordered(self, fn: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
        """Map ``fn`` across ``items`` preserving exact input index order."""
        item_list = list(items)
        if not item_list:
            return []
        if self._effective_workers <= MIN_GRANTED_WORKERS or len(item_list) <= 1:
            return [fn(item) for item in item_list]
        pool = self._ensure_pool(len(item_list))
        table = CanonicalOriginSpine.primitive_table_for_call()
        futures = (
            [pool.submit(fn, item) for item in item_list] if table is None
            else [pool.submit(CanonicalOriginSpine.evaluate_with_primitive_table, fn, item, table)
                  for item in item_list]
        )
        return [fut.result() for fut in futures]

    def close(self) -> None:
        pool = self._pool
        self._pool = None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def map_ordered(
    fn: Callable[[_T], _R],
    items: Sequence[_T],
    *,
    granted_workers: int | None = None,
) -> list[_R]:
    """Run one bounded, order-preserving Map pass with guaranteed pool cleanup."""
    item_list = list(items)
    if not item_list:
        return []
    with BoundedMapPool(granted_workers=granted_workers, max_tasks=len(item_list)) as pool:
        return pool.map_ordered(fn, item_list)


__all__ = [
    "GRANTED_WORKERS_ENV",
    "MAX_GRANTED_WORKERS",
    "MIN_GRANTED_WORKERS",
    "BoundedMapPool",
    "map_ordered",
    "resolve_granted_workers",
]


BYTES_PER_GIB = 1024 * 1024 * 1024


KIB_PER_GIB = 1024 * 1024


SYSCTL_PROBE_TIMEOUT_S = 5


CGROUP_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"


CGROUP_V2_MEMORY_MAX = "/sys/fs/cgroup/memory.max"


CGROUP_V2_MEMORY_CURRENT = "/sys/fs/cgroup/memory.current"


CGROUP_V1_CPU_QUOTA = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"


CGROUP_V1_CPU_PERIOD = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"


CGROUP_V1_MEMORY_LIMIT = "/sys/fs/cgroup/memory/memory.limit_in_bytes"


CGROUP_V1_MEMORY_USAGE = "/sys/fs/cgroup/memory/memory.usage_in_bytes"


CPUSET_EFFECTIVE = "/sys/fs/cgroup/cpuset.cpus.effective"


CGROUP_V2_CPU_FIELDS = 2


UNLIMITED_MARKERS = frozenset({"max", "-1"})


UNLIMITED_MEMORY_BYTES = 1 << 60


DEFAULT_WORKER_RAM_GIB = 1.5
HOST_RESERVED_RAM_GIB = 2.0
MAX_AUTO_POOL_WORKERS = 32


def _read_text(path: str) -> str | None:
    """Read one small sysfs/procfs cell, or ``None`` when unavailable."""
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except TimeoutError:
        raise
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    text = _read_text(path)
    if text is None or text in UNLIMITED_MARKERS or not text.isdigit():
        return None
    return int(text)


def _probe_cgroup_cpus() -> int | None:
    """Effective CPU quota of this process (cgroup v2, then v1, then cpuset)."""
    text = _read_text(CGROUP_V2_CPU_MAX)
    if text:
        fields = text.split()
        if len(fields) == CGROUP_V2_CPU_FIELDS and fields[0] not in UNLIMITED_MARKERS:
            period = int(fields[1]) if fields[1].isdigit() else 0
            quota = int(fields[0]) if fields[0].isdigit() else 0
            if period > 0 and quota > 0:
                return max(1, quota // period)
    quota = _read_int(CGROUP_V1_CPU_QUOTA)
    period = _read_int(CGROUP_V1_CPU_PERIOD)
    if quota is not None and period and quota > 0:
        return max(1, quota // period)
    return None


def _probe_affinity_cpus() -> int | None:
    """CPUs this process may actually run on (Linux/macOS sched affinity)."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is not None:
        try:
            return max(1, len(getter(0)))
        except TimeoutError:
            raise
        except OSError:
            return None
    text = _read_text(CPUSET_EFFECTIVE)
    if text:
        total = 0
        for part in text.split(","):
            bounds = part.split("-")
            try:
                low = int(bounds[0])
                high = int(bounds[-1])
            except ValueError:
                continue
            total += high - low + 1
        if total > 0:
            return total
    return None


def usable_cpu_count() -> int:
    """Min of host CPUs, container CPU quota and process affinity."""
    candidates = [max(1, int(os.cpu_count() or 1))]
    for probe in (_probe_cgroup_cpus(), _probe_affinity_cpus()):
        if probe is not None and probe > 0:
            candidates.append(int(probe))
    return max(1, min(candidates))


def _cgroup_memory_gib() -> tuple[float, float] | None:
    limit = _read_int(CGROUP_V2_MEMORY_MAX)
    usage = _read_int(CGROUP_V2_MEMORY_CURRENT)
    if limit is None or limit >= UNLIMITED_MEMORY_BYTES:
        limit = _read_int(CGROUP_V1_MEMORY_LIMIT)
        usage = _read_int(CGROUP_V1_MEMORY_USAGE)
        if limit is not None and limit >= UNLIMITED_MEMORY_BYTES:
            limit = None
    if limit is None or limit <= 0:
        return None
    used = usage if usage is not None and usage >= 0 else 0
    return (round(limit / BYTES_PER_GIB, 2),
            round(max(0, limit - used) / BYTES_PER_GIB, 2))


def _proc_memory_gib() -> tuple[float, float] | None:
    text = _read_text("/proc/meminfo")
    if not text:
        return None
    total_kib = avail_kib = 0.0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            total_kib = float(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kib = float(line.split()[1])
    if total_kib <= 0.0:
        return None
    avail = avail_kib if avail_kib > 0.0 else total_kib * 0.5
    return (round(total_kib / KIB_PER_GIB, 2), round(avail / KIB_PER_GIB, 2))


class _MemStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _windows_memory_gib() -> tuple[float, float] | None:
    try:
        stat = _MemStatusEx()
        stat.dwLength = ctypes.sizeof(_MemStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return (round(stat.ullTotalPhys / BYTES_PER_GIB, 2),
                    round(stat.ullAvailPhys / BYTES_PER_GIB, 2))
    except TimeoutError:
        raise
    except (AttributeError, OSError):
        return None
    return None


def _sysconf_memory_gib() -> tuple[float, float] | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except TimeoutError:
        raise
    except (AttributeError, ValueError, OSError):
        return None
    if not isinstance(pages, int) or not isinstance(page_size, int):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    total_gib = (pages * page_size) / BYTES_PER_GIB
    avail = total_gib * 0.5
    if "SC_AVPHYS_PAGES" in os.sysconf_names:
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        if isinstance(avail_pages, int) and avail_pages > 0:
            avail = (avail_pages * page_size) / BYTES_PER_GIB
    return (round(total_gib, 2), round(avail, 2))


def _darwin_memory_gib() -> tuple[float, float] | None:
    out = run_owned(ProcessSpec(("sysctl", "-n", "hw.memsize"),
                                Deadline.from_timeout(SYSCTL_PROBE_TIMEOUT_S)))
    if out.timed_out:
        raise TimeoutError("sysctl_memory_probe_timeout")
    if out.exit_code != 0 or not out.stdout.strip().isdigit():
        return None
    total_gib = int(out.stdout.strip()) / BYTES_PER_GIB
    return (round(total_gib, 2), round(total_gib * 0.5, 2))


def probe_memory_gib() -> tuple[float, float]:
    """``(total_gib, available_gib)`` bounded by the container memory limit."""
    container = _cgroup_memory_gib()
    host = _proc_memory_gib()
    if host is None and os.name == "nt":
        host = _windows_memory_gib()
    if host is None:
        host = _sysconf_memory_gib()
    if host is None and sys.platform == "darwin":
        host = _darwin_memory_gib()
    if host is None:
        host = (0.0, 0.0)
    if container is None:
        return host
    total = min(host[0], container[0]) if host[0] > 0.0 else container[0]
    avail = min(host[1], container[1])
    return (round(total, 2), round(max(0.0, avail), 2))


def resolve_jobs(
    requested: int | str | None,
    *,
    task_count: int,
    per_worker_ram_gib: float = DEFAULT_WORKER_RAM_GIB,
) -> int:
    """Resolve ``--jobs auto`` bounded by CPU quota, RAM headroom and task count."""
    tasks = max(1, int(task_count))
    if isinstance(requested, int) and not isinstance(requested, bool):
        return max(1, min(int(requested), tasks))
    text = str(requested or "auto").strip().lower()
    if text != "auto":
        try:
            return max(1, min(int(text), tasks))
        except ValueError:
            return 1
    cpu_count = usable_cpu_count()
    _total_gib, avail_gib = probe_memory_gib()
    if avail_gib > 0.0 and per_worker_ram_gib > 0.0:
        usable_gib = max(per_worker_ram_gib, avail_gib - HOST_RESERVED_RAM_GIB)
        ram_cap = max(1, int(usable_gib // per_worker_ram_gib))
    else:
        ram_cap = cpu_count
    return max(1, min(cpu_count, ram_cap, tasks, MAX_AUTO_POOL_WORKERS))
