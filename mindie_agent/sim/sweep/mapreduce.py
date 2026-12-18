# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded, order-preserving MapReduce with host admission and worker ownership."""

from __future__ import annotations

import ctypes
import errno
import gc
import json
import logging
import math
import multiprocessing
import os
import select
import selectors
import signal
import sys
import threading
import time
from collections.abc import Callable, Hashable, Iterable, Sequence, Sized
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import (
    _MAX_WINDOWS_WORKERS,
    _process_worker,
    _ResultItem,
    _SafeQueue,
)
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.connection import wait as wait_for_processes
from multiprocessing.queues import SimpleQueue
from multiprocessing.synchronize import Event
from pathlib import Path
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    overload,
    runtime_checkable,
)

from mindie_agent.core import platform, process
from mindie_agent.core.outcome import Deadline
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.schema.common import ModelingError

GRANTED_WORKERS_ENV = "MINDIE_GRANTED_WORKERS"
MIN_GRANTED_WORKERS = 1
MAX_GRANTED_WORKERS = 64
_PYTEST_GUARD_ENV_KEYS = frozenset({"PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER"})
_FORKSERVER_DIR_LIMIT = 64
_MP_TEMPDIR_FINALIZER_PRIORITY = -100  # Match multiprocessing.util.get_temp_dir cleanup order.
_MP_TEMP_LOCK = threading.Lock()
_IS_MAPREDUCE_WORKER = False
# A worker builds large, short-lived execution graphs. Avoid repeated full
# collections while a graph is live. Process recycling bounds retained cycles.
_WORKER_GC_THRESHOLDS = (50_000, 50, 50)
_LOGGER = logging.getLogger(__name__)

_PARENT_DEATH_EXIT_CODE = 137
_LINUX_PR_SET_PDEATHSIG = 1
_LINUX_PROC_STAT_START_TIME = 19  # Field 22, counting from field 3 after the comm.
_LINUX_PARENT_POLL_S = 0.25
_DARWIN_PARENT_POLL_S = 0.5
_WIN_SYNCHRONIZE = 0x00100000
_WIN_INFINITE = 0xFFFFFFFF
_WORKER_TERMINATE_GRACE_S = 0.5
_WORKER_KILL_GRACE_S = 0.5
_MANAGER_JOIN_GRACE_S = 0.5
_MAP_WAIT_S = 1.0
_IN_FLIGHT_PER_WORKER = 2

BYTES_PER_GIB = 1024 * 1024 * 1024
CGROUP_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"
CGROUP_V1_CPU_QUOTA = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
CGROUP_V1_CPU_PERIOD = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
CGROUP_V1_MEMORY_LIMIT = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
CGROUP_V1_MEMORY_USAGE = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
CPUSET_EFFECTIVE = "/sys/fs/cgroup/cpuset.cpus.effective"
CGROUP_V2_CPU_FIELDS = 2
UNLIMITED_MARKERS = frozenset({"max", "-1"})
UNLIMITED_MEMORY_BYTES = 1 << 60

SMALL_RAM_HOST_GIB = 16.5
HOST_RESERVED_RAM_FLOOR_GIB = 2.5
DEFAULT_WORKER_RAM_GIB = 1.5
NO_C11_WORKER_RAM_MULTIPLIER = 1.5
MAX_AUTO_POOL_WORKERS = 32
DEFAULT_MAX_TASKS_PER_CHILD_SMALL_RAM = 16
DEFAULT_MAX_TASKS_PER_CHILD_LARGE_RAM = 32
_RECYCLE_SMALL_HOST_GIB = 32.0
_SMALL_RAM_MAX_WORKERS = 2
_HOST_RESERVED_RAM_CAP_GIB = 8.0
_HOST_RESERVED_RAM_FRACTION = 0.15
_CRITICAL_AVAILABLE_GIB = 3.0
_ELEVATED_AVAILABLE_GIB = 6.0
_CRITICAL_SWAP_USED_PCT = 80.0
_ELEVATED_SWAP_USED_PCT = 50.0
_SWAP_SENSITIVE_HOST_GIB = 24.0
_CRITICAL_SWAP_USED_GIB = 4.0
_ELEVATED_SWAP_USED_GIB = 2.0
_CRITICAL_SWAP_RAM_FRACTION = 0.15
_ELEVATED_SWAP_RAM_FRACTION = 0.25

_T = TypeVar("_T")
_R = TypeVar("_R")
PressureLevel = Literal["ok", "elevated", "critical"]


class _Pressure(StrEnum):
    OK = "ok"
    ELEVATED = "elevated"
    CRITICAL = "critical"


class _SwapMetric(StrEnum):
    SWAP = "swap"
    COMMIT = "commit_charge"


class _WorkerSelection(StrEnum):
    AUTO = "auto"


__all__ = [
    "DEFAULT_MAX_TASKS_PER_CHILD_LARGE_RAM",
    "DEFAULT_MAX_TASKS_PER_CHILD_SMALL_RAM",
    "DEFAULT_WORKER_RAM_GIB",
    "GRANTED_WORKERS_ENV",
    "HOST_RESERVED_RAM_FLOOR_GIB",
    "MAX_AUTO_POOL_WORKERS",
    "MAX_GRANTED_WORKERS",
    "MIN_GRANTED_WORKERS",
    "NO_C11_WORKER_RAM_MULTIPLIER",
    "SMALL_RAM_HOST_GIB",
    "BoundedMapPool",
    "HostMemoryTelemetry",
    "MapResult",
    "install_parent_death_watchdog",
    "map_ordered",
    "probe_host_memory_telemetry",
    "probe_memory_gib",
    "resolve_granted_workers",
    "resolve_jobs",
    "resolve_max_tasks_per_child",
    "resolve_parallel_workers",
    "usable_cpu_count",
]


@dataclass(frozen=True, slots=True)
class HostMemoryTelemetry:
    total_gib: float
    available_gib: float
    swap_total_gib: float
    swap_used_gib: float
    swap_used_pct: float
    swap_metric_kind: platform.SwapMetricKind
    pressure_level: PressureLevel


@dataclass(frozen=True, slots=True)
class MapResult(Generic[_R]):
    items: tuple[_R, ...]
    completed: int
    total: int
    budget_exceeded: bool
    elapsed_s: float
    budget_s: float | None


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

    if _IS_MAPREDUCE_WORKER:
        return MIN_GRANTED_WORKERS
    if task_count is not None:
        return min(effective, max(MIN_GRANTED_WORKERS, int(task_count)))
    return effective


class _ProcessOptions(TypedDict, total=False):
    tempdir: str


@runtime_checkable
class _ConfiguredProcess(Protocol):
    _config: _ProcessOptions


def _select_mp_context(use_recycling: bool) -> multiprocessing.context.BaseContext:
    if sys.platform.startswith("linux") and use_recycling:
        import tempfile

        current = multiprocessing.current_process()
        if not isinstance(current, _ConfiguredProcess):
            raise RuntimeError("multiprocessing_process_config_missing")
        with _MP_TEMP_LOCK:
            mp_tempdir = tempfile.gettempdir()
            if "tempdir" in current._config:
                mp_tempdir = current._config["tempdir"] or mp_tempdir
            if len(os.fsencode(mp_tempdir)) <= _FORKSERVER_DIR_LIMIT:
                # CPython keeps one forkserver and one socket directory per interpreter.
                # A pytest worker rotates TMPDIR after each test. Give the singleton
                # its own private lifetime without changing the test's tempfile defaults.
                if "tempdir" not in current._config and "pytest" in sys.modules and not _PYTEST_GUARD_ENV_KEYS.isdisjoint(os.environ):
                    from multiprocessing.util import Finalize

                    directory = tempfile.TemporaryDirectory(prefix="pymp-", dir="/tmp")
                    Finalize(None, directory.cleanup, exitpriority=_MP_TEMPDIR_FINALIZER_PRIORITY)
                    current._config["tempdir"] = directory.name
                return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


def _open_linux_pidfd(parent_pid: int) -> int | None:
    try:
        return process._open_linux_pidfd(parent_pid)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno in {errno.ENOSYS, errno.EPERM, errno.EACCES}:
            return None
        raise


def _linux_parent_start_time(stat_path: Path) -> str | None:
    stat = stat_path.read_text(encoding="utf-8", errors="surrogateescape")
    fields = stat[stat.rfind(")") + 1:].split()
    if len(fields) <= _LINUX_PROC_STAT_START_TIME or fields[0] in {"Z", "X"}:
        return None
    return fields[_LINUX_PROC_STAT_START_TIME]


def _watch_linux_proc(parent_pid: int, direct_parent: int) -> None:
    stat_path = Path(f"/proc/{parent_pid}/stat")
    try:
        start_time = _linux_parent_start_time(stat_path)
    except (FileNotFoundError, ProcessLookupError):
        os._exit(_PARENT_DEATH_EXIT_CODE)
    if start_time is None or os.getppid() != direct_parent:
        os._exit(_PARENT_DEATH_EXIT_CODE)

    def watch() -> None:
        try:
            while True:
                time.sleep(_LINUX_PARENT_POLL_S)
                if os.getppid() != direct_parent or _linux_parent_start_time(stat_path) != start_time:
                    break
        finally:
            os._exit(_PARENT_DEATH_EXIT_CODE)

    _start_watchdog(watch)


def _watch_linux_parent(parent_pid: int, direct_parent: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    result: int = prctl(_LINUX_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
    if result != 0:
        _LOGGER.debug("Could not arm PR_SET_PDEATHSIG: %s", os.strerror(ctypes.get_errno()))
    # Linux attaches the signal to the direct parent (the forkserver in a pool).
    if os.getppid() != direct_parent:
        os._exit(_PARENT_DEATH_EXIT_CODE)
    try:
        pidfd = _open_linux_pidfd(parent_pid)
    except ProcessLookupError:
        os._exit(_PARENT_DEATH_EXIT_CODE)
    if pidfd is None:
        _watch_linux_proc(parent_pid, direct_parent)
        return

    selector = selectors.DefaultSelector()

    def watch() -> None:
        try:
            selector.select()
        finally:
            selector.close()
            os.close(pidfd)
            os._exit(_PARENT_DEATH_EXIT_CODE)

    try:
        selector.register(pidfd, selectors.EVENT_READ)
        pending: Sized = selector.select(timeout=0)
        if pending:
            os._exit(_PARENT_DEATH_EXIT_CODE)
        _start_watchdog(watch)
    except BaseException:
        selector.close()
        os.close(pidfd)
        raise


if sys.platform == "darwin":
    def _watch_darwin_parent(parent_pid: int, direct_parent: int) -> None:
        queue = select.kqueue()
        try:
            event = select.kevent(
                parent_pid, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            queue.control([event], 0, 0)

            def watch() -> None:
                try:
                    while True:
                        events = queue.control(None, 1, _DARWIN_PARENT_POLL_S)
                        if events or (parent_pid == direct_parent and os.getppid() != parent_pid):
                            break
                finally:
                    try:
                        queue.close()
                    finally:
                        os._exit(_PARENT_DEATH_EXIT_CODE)

            _start_watchdog(watch)
        except ProcessLookupError:
            os._exit(_PARENT_DEATH_EXIT_CODE)
        except BaseException:
            queue.close()
            raise


class _OpenProcess(Protocol):
    argtypes: list[type[ctypes.c_uint32] | type[ctypes.c_int]]
    restype: type[ctypes.c_void_p]

    def __call__(self, access: int, inherit: bool, pid: int) -> int | None: ...


@runtime_checkable
class _WindowsParentKernel(Protocol):
    OpenProcess: _OpenProcess


def _watch_windows_parent(parent_pid: int) -> None:
    kernel32 = process._load_win32_kernel32()
    if TYPE_CHECKING:
        assert isinstance(kernel32, _WindowsParentKernel)
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    handle = kernel32.OpenProcess(_WIN_SYNCHRONIZE, False, parent_pid)
    if not handle:
        os._exit(_PARENT_DEATH_EXIT_CODE)

    def watch() -> None:
        try:
            kernel32.WaitForSingleObject(handle, _WIN_INFINITE)
        finally:
            kernel32.CloseHandle(handle)
            os._exit(_PARENT_DEATH_EXIT_CODE)

    try:
        _start_watchdog(watch)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise


def _start_watchdog(watch: Callable[[], None]) -> None:
    threading.Thread(target=watch, name="mindie-parent-watchdog", daemon=True).start()


def install_parent_death_watchdog(parent_pid: int) -> None:
    """Exit as soon as the owning process dies, even through a Linux forkserver."""
    if parent_pid <= 0:
        raise ValueError("parent_pid must identify a process")
    if os.name == "nt":
        _watch_windows_parent(parent_pid)
    elif sys.platform == "linux" or sys.platform == "darwin":
        direct_parent = os.getppid()
        if direct_parent == 1:
            os._exit(_PARENT_DEATH_EXIT_CODE)
        if sys.platform == "darwin":
            _watch_darwin_parent(parent_pid, direct_parent)
        else:
            _watch_linux_parent(parent_pid, direct_parent)


def _mapreduce_worker_init(parent_pid: int, start_gate: Event | None = None) -> None:
    global _IS_MAPREDUCE_WORKER
    _IS_MAPREDUCE_WORKER = True
    gc.set_threshold(*_WORKER_GC_THRESHOLDS)
    os.environ[GRANTED_WORKERS_ENV] = str(MIN_GRANTED_WORKERS)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    install_parent_death_watchdog(parent_pid)
    if start_gate is not None:
        start_gate.wait()


@runtime_checkable
class _ExecutorBase(Protocol):
    def _spawn_process(self) -> None: ...


@runtime_checkable
class _ManagerThread(Protocol):
    @property
    def ident(self) -> int | None: ...

    def join(self, timeout: float) -> None: ...


class _Closable(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class _ResultPipe(Protocol):
    _writer: _Closable


def _exited_workers(sentinels: Iterable[int], timeout: float) -> tuple[int, ...]:
    ready: Iterable[Hashable] = wait_for_processes(sentinels, timeout=timeout)
    return tuple(sentinel for sentinel in ready if isinstance(sentinel, int))


class _RecyclingExecutor(ProcessPoolExecutor):
    """Keep workers available across recycling and own their Windows job."""

    _call_queue: _SafeQueue

    def __init__(self, *, workers: int, max_tasks_per_child: int) -> None:
        self.worker_limit = workers
        self.tasks_per_child = max_tasks_per_child
        self._parent_pid = os.getpid()
        super().__init__(
            max_workers=workers, mp_context=_select_mp_context(use_recycling=True),
            initializer=_mapreduce_worker_init, initargs=(self._parent_pid,),
            max_tasks_per_child=max_tasks_per_child,
        )
        self._stop_spawning = False
        self.spawn_error: Exception | None = None
        self._win_job = self._create_win_job() if os.name == "nt" else None

    @staticmethod
    def _create_win_job() -> process._WinHandle:
        kernel32 = process._load_win32_kernel32()
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise process._win32_error()
        limits = process._WinJobExtendedLimitInfo()
        basic: process._WinJobBasicLimitInfo = limits.BasicLimitInformation
        basic.LimitFlags = process._WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            handle, process._WIN_JOB_EXTENDED_LIMIT_INFO, ctypes.pointer(limits), ctypes.sizeof(limits),
        ):
            error = process._win32_error()
            kernel32.CloseHandle(handle)
            raise error
        return handle

    def _adjust_process_count(self) -> None:
        # CPython's idle semaphore can retain tokens from workers that have since
        # recycled. Pending work and the registered process count govern capacity.
        pending: Sized = self._pending_work_items
        while (
            not self._stop_spawning
            and not self._shutdown_thread
            and self.spawn_error is None
            and len(self._processes) < min(self.worker_limit, len(pending))
        ):
            try:
                self._spawn_process()
            except Exception as exc:
                # This hook also runs in the executor manager thread on worker exit.
                # Publish errors to the map owner so it can force-close the pool.
                if self._executor_manager_thread is None:
                    raise
                self.spawn_error = exc
                if not self._processes:
                    # Wake a manager whose last worker retired before a replacement
                    # could start. EOF triggers the executor's broken-pool cleanup.
                    queue: SimpleQueue[_ResultItem | int] = self._result_queue
                    if not isinstance(queue, _ResultPipe):
                        raise RuntimeError("multiprocessing_result_pipe_missing") from exc
                    queue._writer.close()

    def _spawn_process(self) -> None:
        if sys.platform == "win32" and self._win_job is not None:
            # Wait for job assignment before a worker can run a task or spawn descendants.
            context = multiprocessing.get_context("spawn")
            start_gate = context.Event()
            queue: SimpleQueue[_ResultItem | int] = self._result_queue
            worker = context.Process(
                target=_process_worker,
                args=(self._call_queue, queue, _mapreduce_worker_init,
                      (self._parent_pid, start_gate), self.tasks_per_child),
            )
            worker.start()
            pid = worker.pid
            if pid is None:
                raise RuntimeError("multiprocessing_worker_pid_missing")
            self._processes[pid] = worker
            kernel32 = process._load_win32_kernel32()
            if not kernel32.AssignProcessToJobObject(self._win_job, worker.sentinel):
                raise process._win32_error()
            start_gate.set()
            return
        parent = super()
        if TYPE_CHECKING:
            assert isinstance(parent, _ExecutorBase)
        parent._spawn_process()

    def close_job(self) -> None:
        if self._win_job is not None:
            kernel32 = process._load_win32_kernel32()
            kernel32.CloseHandle(self._win_job)
            self._win_job = None

    def force_close(self) -> None:
        manager_thread = None
        try:
            with self._shutdown_lock:
                self._stop_spawning = True
                self._shutdown_thread = True
                self._cancel_pending_futures = True
                manager_thread = self._executor_manager_thread
                if self._executor_manager_thread_wakeup is not None:
                    self._executor_manager_thread_wakeup.wakeup()
                workers = tuple(dict(self._processes).values()) if self._processes is not None else ()
                self.close_job()
                survivors = {worker.sentinel: worker for worker in workers}
                for sentinel in _exited_workers(survivors, timeout=0) if survivors else ():
                    del survivors[sentinel]
                # Also cover a Windows process whose assignment failed during spawn.
                for worker in survivors.values():
                    worker.terminate()
                if os.name != "nt":
                    terminate_deadline = Deadline.from_timeout(_WORKER_TERMINATE_GRACE_S)
                    while survivors and not terminate_deadline.is_expired():
                        for sentinel in _exited_workers(survivors, terminate_deadline.remaining_s()):
                            del survivors[sentinel]
                    for worker in survivors.values():
                        worker.kill()
                join_deadline = Deadline.from_timeout(_WORKER_KILL_GRACE_S)
                for worker in workers:
                    worker.join(join_deadline.remaining_s())
        finally:
            self.shutdown(wait=False, cancel_futures=True)
            if isinstance(manager_thread, _ManagerThread) and manager_thread.ident is not None:
                manager_thread.join(timeout=_MANAGER_JOIN_GRACE_S)


class BoundedMapPool:
    """A lazy pool with bounded dispatch, ordered results and owned workers.

    One-worker maps run inline and check the deadline at item boundaries. A
    currently executing inline callable must return before the map can stop.
    """

    def __init__(
        self,
        *,
        granted_workers: int | None = None,
        max_tasks: int | None = None,
        max_tasks_per_child: int | None = None,
        deadline: Deadline | None = None,
        progress_cb: Callable[[int, int, int], None] | None = None,
    ) -> None:
        self._has_task_bound = max_tasks is not None
        self._effective_workers = resolve_granted_workers(granted_workers, task_count=max_tasks)
        if os.name == "nt":
            self._effective_workers = min(self._effective_workers, _MAX_WINDOWS_WORKERS)
        self._max_tasks_per_child = max_tasks_per_child
        self._deadline = deadline
        self._progress_cb = progress_cb
        self._pool: _RecyclingExecutor | None = None

    @property
    def effective_workers(self) -> int:
        return self._effective_workers

    def __enter__(self) -> BoundedMapPool:
        return self

    def _ensure_pool(self, batch_len: int) -> _RecyclingExecutor:
        if self._pool is None:
            workers = self._effective_workers if self._has_task_bound else min(self._effective_workers, batch_len)
            max_tasks_per_child = self._max_tasks_per_child
            if max_tasks_per_child is None:
                max_tasks_per_child = resolve_max_tasks_per_child(probe_host_memory_telemetry())
            self._pool = _RecyclingExecutor(workers=workers, max_tasks_per_child=max_tasks_per_child)
        return self._pool

    @overload
    def map_ordered(
        self, fn: Callable[[_T], _R], items: Sequence[_T], *, deadline: Deadline | None = None,
        allow_partial_on_deadline: Literal[False] = False,
        on_item_complete: Callable[[int, _R], None] | None = None,
    ) -> list[_R]: ...

    @overload
    def map_ordered(
        self, fn: Callable[[_T], _R], items: Sequence[_T], *, deadline: Deadline | None = None,
        allow_partial_on_deadline: Literal[True],
        on_item_complete: Callable[[int, _R], None] | None = None,
    ) -> MapResult[_R]: ...

    @overload
    def map_ordered(
        self, fn: Callable[[_T], _R], items: Sequence[_T], *, deadline: Deadline | None = None,
        allow_partial_on_deadline: bool,
        on_item_complete: Callable[[int, _R], None] | None = None,
    ) -> MapResult[_R] | list[_R]: ...

    def map_ordered(
        self,
        fn: Callable[[_T], _R],
        items: Sequence[_T],
        *,
        deadline: Deadline | None = None,
        allow_partial_on_deadline: bool = False,
        on_item_complete: Callable[[int, _R], None] | None = None,
    ) -> MapResult[_R] | list[_R]:
        """Map items and optionally return the results available within the deadline."""
        started = time.monotonic()
        if self._deadline is not None:
            deadline = self._deadline if deadline is None else self._deadline.tighter(deadline)
        total = len(items)
        workers = min(self._effective_workers, total)
        if self._pool is not None:
            workers = min(workers, self._pool.worker_limit)
        completed: dict[int, _R] = {}

        def record(index: int, result: _R) -> None:
            completed[index] = result
            if on_item_complete is not None:
                on_item_complete(index, result)
            if self._progress_cb is not None:
                self._progress_cb(len(completed), total, workers)

        try:
            if self._progress_cb is not None:
                self._progress_cb(0, total, workers)
            if workers > MIN_GRANTED_WORKERS:
                self._map_parallel(fn, items, workers, deadline, record)
            else:
                for index, item in enumerate(items):
                    if deadline is not None and deadline.is_expired():
                        break
                    result = fn(item)
                    if deadline is not None and deadline.is_expired():
                        break
                    record(index, result)
        except BaseException:
            self.close(force=True)
            raise

        budget_exceeded = len(completed) < total and deadline is not None and deadline.is_expired()
        if budget_exceeded:
            self.close(force=True)
            if not allow_partial_on_deadline:
                raise TimeoutError(f"map_ordered deadline exceeded ({len(completed)}/{total} completed)")
        ordered = [completed[index] for index in sorted(completed)]
        if not allow_partial_on_deadline:
            return ordered
        return MapResult(
            tuple(ordered), len(ordered), total, budget_exceeded, time.monotonic() - started,
            deadline.remaining_s(now=started) if deadline is not None else None,
        )

    def _map_parallel(
        self, fn: Callable[[_T], _R], items: Sequence[_T], workers: int, deadline: Deadline | None,
        record: Callable[[int, _R], None],
    ) -> None:
        if deadline is not None and deadline.is_expired():
            return
        pool = self._ensure_pool(len(items))
        table = CanonicalOriginSpine.primitive_table_for_call()
        in_flight: dict[Future[_R], int] = {}
        max_in_flight = max(1, min(len(items), _IN_FLIGHT_PER_WORKER * workers))
        next_index = 0
        while True:
            if pool.spawn_error is not None:
                raise pool.spawn_error
            while len(in_flight) < max_in_flight and next_index < len(items):
                if deadline is not None and deadline.is_expired():
                    return
                item = items[next_index]
                future = (
                    pool.submit(fn, item) if not table.present else
                    pool.submit(CanonicalOriginSpine.evaluate_with_primitive_table, fn, item, table.value)
                )
                in_flight[future] = next_index
                next_index += 1
                if pool.spawn_error is not None:
                    raise pool.spawn_error
            if not in_flight:
                return
            timeout = _MAP_WAIT_S if deadline is None else min(_MAP_WAIT_S, deadline.remaining_s())
            done, _ = wait(in_flight, timeout=timeout, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=in_flight.__getitem__):
                record(in_flight.pop(future), future.result())
            if deadline is not None and deadline.is_expired():
                return

    def close(self, *, force: bool = False) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if force:
            pool.force_close()
        else:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            finally:
                pool.close_job()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        self.close(force=exc_type is not None)


def map_ordered(
    fn: Callable[[_T], _R], items: Sequence[_T], *, granted_workers: int | None = None,
) -> list[_R]:
    """Run one bounded, order-preserving map pass with worker cleanup."""
    with BoundedMapPool(granted_workers=granted_workers, max_tasks=len(items)) as pool:
        return pool.map_ordered(fn, items)


def _read_text(path: str) -> str | None:
    """Read one small sysfs/procfs cell, or ``None`` when unavailable."""
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except FileNotFoundError:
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
    v1_quota = _read_int(CGROUP_V1_CPU_QUOTA)
    v1_period = _read_int(CGROUP_V1_CPU_PERIOD)
    if v1_quota is not None and v1_period and v1_quota > 0:
        return max(1, v1_quota // v1_period)
    return None


def _probe_affinity_cpus() -> int | None:
    """CPUs this process may actually run on (Linux/macOS sched affinity)."""
    if sys.platform == "linux":
        try:
            from os import sched_getaffinity
        except ImportError as exc:
            _LOGGER.debug("Process CPU affinity unavailable: %s", exc)
        else:
            return max(1, len(sched_getaffinity(0)))
    text = _read_text(CPUSET_EFFECTIVE)
    if text:
        total = 0
        for part in text.split(","):
            bounds = part.split("-")
            try:
                low = int(bounds[0])
                high = int(bounds[-1])
            except ValueError as exc:
                raise ModelingError(f"cpuset_range_invalid:{part}") from exc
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
    # The platform probe has already intersected the full cgroup v2 hierarchy.
    limit = _read_int(CGROUP_V1_MEMORY_LIMIT)
    if limit is None or not 0 < limit < UNLIMITED_MEMORY_BYTES:
        return None
    usage = _read_int(CGROUP_V1_MEMORY_USAGE)
    return limit / BYTES_PER_GIB, max(0, limit - usage) / BYTES_PER_GIB if usage is not None else 0.0


def _pressure_level(
    total_gib: float, available_gib: float, swap_used_gib: float, swap_used_pct: float,
    swap_metric_kind: platform.SwapMetricKind,
) -> PressureLevel:
    is_commit = swap_metric_kind == _SwapMetric.COMMIT.value
    swap_sensitive = swap_metric_kind == _SwapMetric.SWAP.value and total_gib <= _SWAP_SENSITIVE_HOST_GIB
    low_ram_critical = total_gib <= 0.0 or available_gib < total_gib * _CRITICAL_SWAP_RAM_FRACTION
    low_ram_elevated = total_gib <= 0.0 or available_gib < total_gib * _ELEVATED_SWAP_RAM_FRACTION
    if (available_gib < _CRITICAL_AVAILABLE_GIB
            or (swap_used_pct >= _CRITICAL_SWAP_USED_PCT and (is_commit or swap_sensitive or low_ram_critical))
            or (swap_sensitive and swap_used_gib >= _CRITICAL_SWAP_USED_GIB)):
        return "critical"
    if (available_gib < _ELEVATED_AVAILABLE_GIB
            or (swap_used_pct >= _ELEVATED_SWAP_USED_PCT and (is_commit or swap_sensitive or low_ram_elevated))
            or (swap_sensitive and swap_used_gib >= _ELEVATED_SWAP_USED_GIB)):
        return "elevated"
    return "ok"


def probe_host_memory_telemetry() -> HostMemoryTelemetry:
    """Read platform RAM and swap/commit counters and intersect RAM with cgroups."""
    try:
        ram = platform.check_local_ram_circuit_breaker(min_available_bytes=0, max_swap_used_pct=100.0)
    except platform.PlatformProbeError as exc:
        _LOGGER.warning("Simulation host memory telemetry unavailable: %s", exc)
        return HostMemoryTelemetry(0.0, 0.0, 0.0, 0.0, 0.0, "swap", "critical")
    total_gib = ram.total_bytes / BYTES_PER_GIB
    available_gib = ram.available_bytes / BYTES_PER_GIB
    container = _cgroup_memory_gib() if sys.platform.startswith("linux") else None
    if container is not None:
        total_gib = min(total_gib, container[0])
        available_gib = min(available_gib, container[1])
    if ram.swap_metric_kind == _SwapMetric.COMMIT.value:
        swap_total, swap_used, swap_pct = ram.commit_total_bytes, ram.commit_used_bytes, ram.commit_used_pct
    else:
        swap_total, swap_used, swap_pct = ram.swap_total_bytes, ram.swap_used_bytes, ram.swap_used_pct
    swap_used_gib = swap_used / BYTES_PER_GIB
    return HostMemoryTelemetry(
        total_gib, available_gib, swap_total / BYTES_PER_GIB, swap_used_gib, swap_pct, ram.swap_metric_kind,
        _pressure_level(total_gib, available_gib, swap_used_gib, swap_pct, ram.swap_metric_kind),
    )


def probe_memory_gib() -> tuple[float, float]:
    """Return container-bounded total and available memory in GiB."""
    telemetry = probe_host_memory_telemetry()
    return telemetry.total_gib, telemetry.available_gib


def resolve_max_tasks_per_child(telemetry: HostMemoryTelemetry) -> int:
    if telemetry.total_gib <= _RECYCLE_SMALL_HOST_GIB or telemetry.pressure_level != _Pressure.OK.value:
        return DEFAULT_MAX_TASKS_PER_CHILD_SMALL_RAM
    return DEFAULT_MAX_TASKS_PER_CHILD_LARGE_RAM


def _safe_worker_count(tasks: int, per_worker_ram_gib: float, c11_active: bool) -> int:
    telemetry = probe_host_memory_telemetry()
    small_host = telemetry.total_gib <= SMALL_RAM_HOST_GIB
    reserve_gib = min(_HOST_RESERVED_RAM_CAP_GIB, max(
        HOST_RESERVED_RAM_FLOOR_GIB, telemetry.total_gib * _HOST_RESERVED_RAM_FRACTION,
    ))
    worker_gib = per_worker_ram_gib * (1.0 if c11_active else NO_C11_WORKER_RAM_MULTIPLIER)
    if (telemetry.pressure_level == _Pressure.CRITICAL.value or telemetry.available_gib < reserve_gib + worker_gib
            or (small_host and (telemetry.pressure_level != _Pressure.OK.value
                                or telemetry.available_gib < _ELEVATED_AVAILABLE_GIB or not c11_active))):
        return MIN_GRANTED_WORKERS
    ram_cap = max(1, int((telemetry.available_gib - reserve_gib) // worker_gib))
    host_cap = _SMALL_RAM_MAX_WORKERS if small_host else MAX_AUTO_POOL_WORKERS
    return max(1, min(usable_cpu_count(), ram_cap, host_cap, tasks))


def resolve_jobs(
    requested: int | str | None,
    *,
    task_count: int,
    per_worker_ram_gib: float = DEFAULT_WORKER_RAM_GIB,
    c11_active: bool = True,
    force_jobs: bool = False,
    report_clamp: bool = True,
) -> int:
    """Resolve automatic or explicit jobs using CPU, RAM and swap admission."""
    tasks = max(1, int(task_count))
    text = "auto" if requested is None or requested == "" else str(requested).strip().lower()
    requested_jobs = None
    if text != _WorkerSelection.AUTO:
        try:
            requested_jobs = max(1, int(text))
        except ValueError:
            return MIN_GRANTED_WORKERS
        if force_jobs or requested_jobs == MIN_GRANTED_WORKERS:
            return min(requested_jobs, tasks)
    if not math.isfinite(per_worker_ram_gib) or per_worker_ram_gib <= 0.0:
        per_worker_ram_gib = DEFAULT_WORKER_RAM_GIB
    safe_workers = _safe_worker_count(tasks, per_worker_ram_gib, c11_active)
    if requested_jobs is None:
        return safe_workers
    if report_clamp and requested_jobs > safe_workers:
        event: dict[str, str | int] = {
            "event": "sim_jobs_clamped", "requested_jobs": requested_jobs, "safe_workers": safe_workers,
        }
        print(json.dumps(event), file=sys.stderr, flush=True)
    return min(requested_jobs, safe_workers)


def resolve_parallel_workers(
    requested: int | str | None,
    *,
    task_count: int,
    per_worker_ram_gib: float = DEFAULT_WORKER_RAM_GIB,
    c11_active: bool = True,
    report_clamp: bool = True,
) -> int:
    """Resolve safe parallel workers while honoring pytest guards and nested-worker clamps."""
    tasks = max(1, int(task_count))
    if tasks <= MIN_GRANTED_WORKERS or _IS_MAPREDUCE_WORKER:
        return MIN_GRANTED_WORKERS
    if isinstance(requested, bool):
        raise ModelingError(f"invalid_jobs:{requested!r}")
    if isinstance(requested, int):
        if requested < MIN_GRANTED_WORKERS:
            raise ModelingError(f"invalid_jobs:{requested!r}")
        return resolve_jobs(
            requested,
            task_count=tasks,
            per_worker_ram_gib=per_worker_ram_gib,
            c11_active=c11_active,
            report_clamp=report_clamp,
        )
    text = "auto" if requested is None or not str(requested).strip() else str(requested).strip().lower()
    if text != _WorkerSelection.AUTO:
        try:
            parsed = int(text)
        except ValueError as exc:
            raise ModelingError(f"invalid_jobs:{requested!r}") from exc
        if parsed < MIN_GRANTED_WORKERS:
            raise ModelingError(f"invalid_jobs:{requested!r}")
        return resolve_jobs(
            parsed,
            task_count=tasks,
            per_worker_ram_gib=per_worker_ram_gib,
            c11_active=c11_active,
            report_clamp=report_clamp,
        )
    if any(os.environ.get(key) for key in _PYTEST_GUARD_ENV_KEYS):
        return resolve_granted_workers(None, task_count=tasks)
    return resolve_jobs(
        "auto",
        task_count=tasks,
        per_worker_ram_gib=per_worker_ram_gib,
        c11_active=c11_active,
    )
