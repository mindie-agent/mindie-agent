# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""HCCL joint-subgraph runtime, dataflow execution and observation emission.

[Role]
  Own ``TorchJointRuntime`` (HCCL axis/subgroup construction and ``NPUGraph``
  capture/replay), the ``OperatorExecutor`` dataflow scope, and the S0/S1
  topological cut helpers for ``bench subgraph``.

[Invariants]
  * Axis and declared subgroup sets are created in deterministic sorted order
    with contiguous rank chunks; every rank calls ``new_group`` for every chunk
    and a failure destroys the process group before re-raising.
  * Excluded S1 nodes that depend on a timed node follow it into ``post``;
    excluded nodes with no timed dependency stay in ``pre``.
  * Boundary nodes pass upstream tensors through verbatim. Cached builders
    can read the current producer output at launch.

[Timeouts & Locks]
  Process-group initialization uses ``timeout_s``; no host locks.

[Side-Effect Policy]
  Creates/destroys one HCCL process group when ``world_size > 1`` and appends
  JSONL rows to the caller-supplied ``ObservationJournal``.
"""

from __future__ import annotations

import gc
import importlib
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum, auto
from pathlib import Path
from typing import Any

from ...contracts.ir import ExecutionPlan
from ...core.dfx_progress import (
    ProgressTracker,
    RankHeartbeat,
    progress_stderr,
    resolve_progress_dir,
    write_rank_heartbeat,
)
from ..sources import _dfx_trace
from ..sources.events import ProfilerUsageError
from .env_fingerprint import infer_soc_arch
from .observations import DEFAULT_OBSERVATION_BOUNDARY, _emit_case_observations, timing_rows
from .operators import (
    COLLECTIVE_OPS,
    ELEMENT_BYTES,
    build_operator_enqueue,
    device_of,
    supports_cold_ring,
    torch_dtype,
)
from .operators_common import require_declared_dtype, shape_evidence_problem, shape_of
from .planner import (
    BackendCapabilities,
    GangPlan,
    compile_wire_case,
    node_group_for_rank,
    timed_leaf_for_rank,
)
from .profiles import profile_section
from .timing import (
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    estimate_working_set_bytes,
    make_l2_flush_op,
)

_CFG = profile_section("subgraph")
EXECUTION_MODES = ("eager", "aclgraph")
DEFAULT_EXECUTION_MODES = tuple(str(m) for m in (_CFG.get("default_execution_modes") or EXECUTION_MODES))
DECODE_GRAPH_POLICY = str(_CFG.get("decode_graph_policy") or "FULL_DECODE_ONLY")
BOUNDARY_BYTES = int(_CFG["boundary_bytes"])
_PG_TIMEOUT_S = float(_CFG["process_group_timeout_s"])
_ALLCLOSE_TOL = float(_CFG["allclose_tol"])
_REASON_LIMIT = int(_CFG["max_reason_chars"])
_GRAPH_CAPTURE_MAX_ATTEMPTS = int(_CFG["graph_capture_max_attempts"])
_GRAPH_GC_INTERVAL = int(_CFG["graph_gc_interval"])
FLOAT32_NAME = "float32"
INTRA_NODE_HCCS_ROUTE = "intra_node_hccs"
INTRA_NODE_HCCS_GROUP_SIZE = 2 * 2
CANONICAL_ROUTE_GROUP_SIZES = {"intra_package_die": 2, "intra_package_sio": 2}
_GRAPH_BOUNDARY_BUILDER = "graph_boundary"

def _rank_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value) if int(value) > 1 else None

def _rank_sequence(value: Any) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return ()
    ranks = {int(item) for item in value if isinstance(item, int) and not isinstance(item, bool)}
    return tuple(sorted(ranks))

def _axis_group_sizes(parallel: Mapping[str, Any] | None) -> dict[str, int]:
    declared_all = dict(parallel or {})
    sizes: dict[str, int] = {}
    for axis in sorted(("tp", "ep", "sp", "mc2")):
        declared = declared_all.get(axis)
        if isinstance(declared, bool):
            if not declared:
                continue
            size = max(int(declared_all.get("tp") or 1), int(declared_all.get("ep") or 1))
        else:
            size = int(declared or 1)
        if size > 1:
            sizes[axis] = size
    return sizes

def _route_group_size(route: str, world_size: int) -> int | None:
    if route == INTRA_NODE_HCCS_ROUTE:
        return min(int(world_size), INTRA_NODE_HCCS_GROUP_SIZE)
    return CANONICAL_ROUTE_GROUP_SIZES.get(route)

def _case_group_sizes(cases: Sequence[Mapping[str, Any]], world_size: int) -> set[tuple[str, int]]:
    sizes: set[tuple[str, int]] = set()
    for case in cases:
        if not isinstance(case, Mapping):
            continue
        if isinstance(case.get("parallel"), Mapping):
            sizes.update(_axis_group_sizes(case["parallel"]).items())
        for node in case.get("nodes") or ():
            if not isinstance(node, Mapping):
                continue
            name = node.get("group") or node.get("route")
            if not name or _rank_sequence(node.get("group_ranks")) or _rank_sequence(node.get("participants")):
                continue
            participants = node.get("participants")
            size = (_rank_count(node.get("group_size"))
                    or (_rank_count(len(participants)) if isinstance(participants, (list, tuple, set, frozenset)) else _rank_count(participants))
                    or _route_group_size(str(node.get("route") or ""), world_size))
            if size is not None and 1 < size <= world_size:
                sizes.add((str(name), int(size)))
    return sizes

def _explicit_case_group_name(case: Mapping[str, Any]) -> str:
    return str(case.get("group") or case.get("case_id") or "group")


def _explicit_node_group_name(node: Mapping[str, Any]) -> str:
    return str(node.get("group") or node.get("route") or node.get("node_id") or "group")


def _explicit_group_specs(cases: Sequence[Mapping[str, Any]]) -> list[tuple[str, tuple[int, ...], bool]]:
    specs: set[tuple[str, tuple[int, ...], bool]] = set()
    for case in cases:
        if not isinstance(case, Mapping):
            continue
        case_ranks = _rank_sequence(case.get("group_ranks")) or _rank_sequence(case.get("participants"))
        if case_ranks:
            specs.add((_explicit_case_group_name(case), case_ranks, False))
        for node in case.get("nodes") or ():
            if not isinstance(node, Mapping):
                continue
            ranks = _rank_sequence(node.get("group_ranks")) or _rank_sequence(node.get("participants"))
            if ranks:
                specs.add((_explicit_node_group_name(node), ranks, not bool(case_ranks)))
    return sorted(specs)

def _cosets_for_ranks(ranks: tuple[int, ...], world_size: int, *, spmd: bool) -> list[list[int]]:
    count = len(ranks)
    if count < 2 or any(rank < 0 or rank >= world_size for rank in ranks):
        return []
    stride = ranks[1] - ranks[0]
    span = count * stride
    if (spmd and ranks[0] == 0 and stride > 0 and span <= world_size and world_size % span == 0
            and all(ranks[idx] == idx * stride for idx in range(count))):
        return [[base + lane + idx * stride for idx in range(count)]
                for base in range(0, world_size, span) for lane in range(stride)]
    return [list(ranks)]

def _partition_chunks(world_size: int, group_size: int) -> list[list[int]]:
    return [list(range(start, min(start + group_size, world_size))) for start in range(0, world_size, group_size)]

def _is_oom_error(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def _empty_device_cache(
    torch: Any, torch_npu: Any = None, *, reclaim_virt_addr: bool = False
) -> None:
    holders = (getattr(torch, "npu", None) if torch is not None else None, torch_npu)
    emptied = False
    for holder in holders:
        if holder is None:
            continue
        cleaner = getattr(holder, "empty_cache", None)
        if not emptied and callable(cleaner):
            try:
                cleaner()
                emptied = True
            except TimeoutError:
                raise
            except (RuntimeError, OSError, AttributeError) as exc:
                _dfx_trace.record_degraded("npu_empty_cache_failed", f"{type(exc).__name__}: {exc}")
        if reclaim_virt_addr:
            virt_cleaner = getattr(holder, "empty_virt_addr_cache", None)
            if callable(virt_cleaner):
                try:
                    virt_cleaner()
                    reclaim_virt_addr = False
                except TimeoutError:
                    raise
                except (RuntimeError, OSError, AttributeError) as exc:
                    _dfx_trace.record_degraded(
                        "npu_empty_virt_addr_cache_failed", f"{type(exc).__name__}: {exc}"
                    )


def _enter_graph_ctx(graph_ctx: Any, graph: Any, pool: Any) -> Any:
    if pool is not None:
        return graph_ctx(graph, pool=pool)
    return graph_ctx(graph)


class _GroupState(Enum):
    NON_MEMBER = auto()
    NO_GROUP = auto()


class ControlChannel:
    """Rank messages on torchrun's CPU rendezvous store, independent of HCCL."""

    def __init__(self, store: Any, rank: int, timeout_s: float) -> None:
        self.store, self.rank, self.timeout_s = store, rank, timeout_s
        self.generations: dict[tuple[int, ...], int] = {}

    def abort(self, reason: str) -> None:
        self.store.compare_set("abort", "", f"rank {self.rank}: {reason}"[:_REASON_LIMIT])

    def check(self) -> None:
        if self.store.check(["abort"]):
            reason = self.store.get("abort").decode()
            raise ProfilerUsageError(f"bench_gang_aborted: {reason}")

    def gather(self, ranks: Sequence[int], payload: Any) -> list[Any]:
        membership = tuple(ranks)
        generation = self.generations.get(membership, 0)
        group = ",".join(map(str, membership))
        return rank_call(f"control:{group}", "control_barrier", generation, self._gather, membership, payload, generation)

    def _gather(self, ranks: tuple[int, ...], payload: Any, generation: int) -> list[Any]:
        membership = ranks
        self.generations[membership] = generation + 1
        scope = f"{','.join(map(str, membership))}/{generation}"
        keys = [f"{scope}/{rank}" for rank in ranks]
        self.store.set(f"{scope}/{self.rank}", json.dumps(payload))
        deadline = time.monotonic() + self.timeout_s
        while not self.store.check(keys):
            self.check()
            if time.monotonic() >= deadline:
                self.abort(f"control vote {generation} timed out")
                raise TimeoutError(f"bench_gang_vote_timeout: {generation}")
            time.sleep(0.01)
        self.check()
        return [json.loads(self.store.get(key)) for key in keys]


class _RankProgress:
    def __init__(self, directory: Path, rank: int) -> None:
        self.directory, self.rank = directory, rank
        self.device_id: int | None = None
        self.case_id = ""
        self.operation: tuple[str, int | None] = ("", None)
        self._ack = time.time()
        self._latest: RankHeartbeat | None = None
        self._written: RankHeartbeat | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True, name="mindie-dfx-rank")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join()
        self._flush()

    def _sample(self) -> None:
        while not self._stop.wait(.25):
            self._flush()

    def _flush(self) -> None:
        with self._lock:
            status = self._latest
            if status is not None and status != self._written:
                write_rank_heartbeat(self.directory, status)
                self._written = status

    def call(self, group_id: str, phase: str, op_index: int | None, fn, *args,
             sampled: bool = False, device_pending: bool = False, **kwargs):
        self._latest = RankHeartbeat(self.rank, phase, self.case_id, op_index, group_id, self.device_id, self._ack, phase)
        if not sampled:
            self._flush()
        result = fn(*args, **kwargs)
        self._ack = time.time()
        phase, waiting = ("device_wait", group_id) if device_pending else ("acked", "")
        self._latest = RankHeartbeat(self.rank, phase, self.case_id, op_index, waiting, self.device_id, self._ack, group_id)
        if not sampled:
            self._flush()
        return result

    def device_done(self) -> None:
        status = self._latest
        if status is not None and status.phase == "device_wait":
            self._ack = time.time()
            self._latest = RankHeartbeat(self.rank, "acked", status.case_id, status.op_index, "", self.device_id,
                                         self._ack, status.waiting_on_group)


@dataclass(frozen=True, slots=True)
class BenchProgress:
    tracker: ProgressTracker | None
    rank: _RankProgress | None


_IDLE_PROGRESS = BenchProgress(None, None)
_BENCH_PROGRESS: ContextVar[BenchProgress] = ContextVar("bench_progress", default=_IDLE_PROGRESS)


@contextmanager
def bench_progress(command: str, *, out_dir=None, rank: int = 0, world_size: int = 1):
    active = _BENCH_PROGRESS.get()
    if active.tracker is not None or active.rank is not None:
        yield active
        return
    with ExitStack() as stack:
        directory = resolve_progress_dir(out_dir=out_dir)
        tracker = stack.enter_context(ProgressTracker("profiler", command, dfx_dir=directory,
                                      emit_stderr=progress_stderr())) if rank == 0 else None
        worker = stack.enter_context(_RankProgress(directory, rank)) if directory and world_size > 1 else None
        active = BenchProgress(tracker, worker)
        token = _BENCH_PROGRESS.set(active)
        try:
            yield active
        finally:
            _BENCH_PROGRESS.reset(token)


def set_rank_device(device: Mapping[str, Any]) -> None:
    worker = _BENCH_PROGRESS.get().rank
    if worker is not None:
        device_id = device.get("physical_id")
        worker.device_id = device_id if device_id is not None else device.get("ordinal")


def bench_stage(stage: str, *, item: str | None = None, items_total: int | None = None) -> None:
    progress = _BENCH_PROGRESS.get().tracker
    if progress is not None:
        progress.stage(stage, item=item or "", items_total=items_total, carry_items=item is None)


def bench_advance(item: str, *, count: int = 1) -> None:
    progress = _BENCH_PROGRESS.get().tracker
    if progress is not None:
        progress.advance(item=item, count=count)


def bench_cases(cases, total: int):
    active = _BENCH_PROGRESS.get()
    for index, row in enumerate(cases):
        item = str(row[0].get("case_id") or index)
        if active.rank is not None:
            active.rank.case_id = item
            active.rank.operation = ("", None)
        if active.tracker is not None:
            active.tracker.stage("warmup", item=item, items_total=total, items_done=index)
        yield row
        if active.tracker is not None:
            active.tracker.advance(item=item)


def rank_call(group_id: str, phase: str, op_index: int | None, fn, *args,
              sampled: bool = False, device_pending: bool = False, **kwargs):
    worker = _BENCH_PROGRESS.get().rank
    if worker is None:
        return fn(*args, **kwargs)
    return worker.call(group_id, phase, op_index, fn, *args, sampled=sampled, device_pending=device_pending, **kwargs)


def _ack_device_work() -> None:
    worker = _BENCH_PROGRESS.get().rank
    if worker is not None:
        worker.device_done()


class TorchJointRuntime:
    """HCCL group construction plus ACLGraph capture/replay adapter."""

    def __init__(self, torch: Any, *, rank: int = 0, world_size: int = 1,
                 parallel: Mapping[str, Any] | None = None, cases: Sequence[Mapping[str, Any]] = (),
                 timeout_s: float = _PG_TIMEOUT_S, gang: GangPlan | None = None) -> None:
        self.torch, self.rank, self.world_size = torch, int(rank), int(world_size)
        self.parallel, self.cases, self.timeout_s = dict(parallel or {}), tuple(cases), float(timeout_s)
        self.groups: dict[str, Any] = {}
        self.gang = gang
        self.control: ControlChannel | None = None
        self._created_groups: list[Any] = []
        self.initialized, self.dist = False, None
        self._graph_pool: Any = None
        self._graph_captures = 0

    def _create_groups(self) -> None:
        pairs = set(_axis_group_sizes(self.parallel).items()) | _case_group_sizes(self.cases, self.world_size)
        for name, size in sorted(pairs):
            if not 1 < size <= self.world_size:
                continue
            for chunk in _partition_chunks(self.world_size, size):
                if len(chunk) < 2:
                    continue
                group = rank_call(f"{name}{size}@{chunk[0]}", "new_group", None, self.dist.new_group, chunk)
                if self.rank in chunk:
                    self.groups[f"{name}:{size}"] = group
                    self.groups.setdefault(name, group)
        explicit_cache: dict[tuple[int, ...], Any] = {}
        for name, ranks, spmd in _explicit_group_specs(self.cases):
            template_sig = ",".join(str(r) for r in ranks)
            for coset in _cosets_for_ranks(ranks, self.world_size, spmd=spmd):
                key = tuple(coset)
                if key not in explicit_cache:
                    explicit_cache[key] = rank_call(f"{name}@{coset[0]}", "new_group", None, self.dist.new_group, coset)
                group = explicit_cache[key]
                if self.rank in coset:
                    coset_sig = ",".join(str(r) for r in coset)
                    self.groups[f"{name}@{template_sig}"] = group
                    self.groups[f"{name}@{coset_sig}"] = group
                    self.groups.setdefault(f"{name}:{len(coset)}", group)
                    self.groups.setdefault(name, group)

    def _boot_compiled_groups(self, store: Any, timeout: timedelta) -> None:
        gang = self.gang
        self.control = ControlChannel(self.dist.PrefixStore("mindie-profiler", store), self.rank, self.timeout_s)
        hashes = self.control.gather(gang.world_ranks, gang.sha256)
        if any(digest != gang.sha256 for digest in hashes):
            raise ProfilerUsageError("bench_gang_plan_mismatch")
        rank_call("world", "init_process_group", None, self.dist.init_process_group, "hccl",
                  store=store, rank=self.rank, world_size=self.world_size, timeout=timeout)
        self.initialized = True
        for group in gang.create_order:
            self.control.check()
            if group.ordered_ranks == gang.world_ranks:
                handle = self.dist.group.WORLD
            else:
                handle = rank_call(group.id, "new_group", None, self.dist.new_group, list(group.ordered_ranks),
                                   timeout=timeout, use_local_synchronization=False)
                if self.rank in group.members:
                    self._created_groups.append(handle)
            if self.rank in group.members and tuple(self.dist.get_process_group_ranks(handle)) != group.ordered_ranks:
                raise ProfilerUsageError(f"bench_collective_backend_rank_order_mismatch: {group.id}")
            self.groups[group.id] = handle if self.rank in group.members else _GroupState.NON_MEMBER
            self.control.gather(gang.world_ranks, group.id)

    def init_process_group(self) -> dict[str, Any]:
        """Create all compiled groups before the campaign admits any rank to a case."""
        bench_stage("hccl_init_groups", item="world")
        self.dist = importlib.import_module("torch.distributed")
        if self.world_size > 1 or (self.gang is not None and self.gang.create_order):
            timeout = timedelta(seconds=self.timeout_s)
            ready = False
            try:
                if self.gang is None:
                    rank_call("world", "init_process_group", None, self.dist.init_process_group, "hccl",
                              rank=self.rank, world_size=self.world_size, timeout=timeout)
                    self.initialized = True
                    self._create_groups()
                else:
                    rendezvous = self.dist.rendezvous("env://", self.rank, self.world_size, timeout=timeout)
                    store, _, _ = rank_call("world", "rendezvous", None, next, rendezvous)
                    self._boot_compiled_groups(store, timeout)
                ready = True
            finally:
                if not ready:
                    self.abort("group initialization failed")
                    self.close()
        return {"world_size": self.world_size, "rank": self.rank,
                "groups": sorted(self.groups), "initialized": self.initialized}

    def abort(self, reason: str) -> None:
        if self.control is not None:
            self.control.abort(reason)

    def close(self) -> None:
        poisoned = self.control is not None and self.control.store.check(["abort"])
        if self.initialized and not poisoned:
            for handle in reversed(self._created_groups):
                self.dist.destroy_process_group(handle)
            self.dist.destroy_process_group()
        self.initialized = False
        self._created_groups.clear()
        self.groups.clear()
        self._graph_pool = None

    def synchronize(self) -> None:
        sync = getattr(self.torch.npu, "synchronize", None)
        if callable(sync):
            worker = _BENCH_PROGRESS.get().rank
            if worker is not None and worker.operation[0]:
                group, op_index = worker.operation
                worker.call(group, "device_synchronize", op_index, sync)
            else:
                sync()

    @property
    def graph_available(self) -> bool:
        npu = getattr(self.torch, "npu", None)
        return callable(getattr(npu, "NPUGraph", None)) and callable(getattr(npu, "graph", None))

    def _ensure_graph_pool(self) -> Any:
        if self._graph_pool is not None:
            return self._graph_pool
        npu = getattr(self.torch, "npu", None)
        pool_factory = getattr(npu, "graph_pool_handle", None)
        if callable(pool_factory):
            try:
                self._graph_pool = pool_factory()
            except TimeoutError:
                raise
            except (RuntimeError, OSError, AttributeError) as exc:
                _dfx_trace.record_degraded("npu_graph_pool_handle_failed", f"{type(exc).__name__}: {exc}")
                self._graph_pool = None
        return self._graph_pool

    def release_graph(
        self, captured_or_graph: Any, *, reclaim_virt_addr: bool = False, full_gc: bool = True
    ) -> None:
        """Synchronize, drop outputs, reset ``NPUGraph``, collect cycles, and flush cache."""
        graph_obj = (
            captured_or_graph[0]
            if isinstance(captured_or_graph, tuple) and captured_or_graph
            else captured_or_graph
        )
        captured_or_graph = None
        try:
            try:
                self.synchronize()
            except TimeoutError:
                raise
            except (RuntimeError, OSError, AttributeError) as exc:
                _dfx_trace.record_degraded("npu_graph_release_sync_failed", f"{type(exc).__name__}: {exc}")
        finally:
            gc.collect() if full_gc else gc.collect(0)
            reset_graph = getattr(graph_obj, "reset", None) if graph_obj is not None else None
            if callable(reset_graph):
                try:
                    reset_graph()
                except TimeoutError:
                    raise
                except (RuntimeError, OSError, AttributeError) as exc:
                    _dfx_trace.record_degraded("npu_graph_reset_failed", f"{type(exc).__name__}: {exc}")
            graph_obj = None
            _empty_device_cache(self.torch, reclaim_virt_addr=reclaim_virt_addr)

    def capture(
        self,
        call: Callable[[], Any],
        case_id: str,
        *,
        on_before_retry: Callable[[], Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        npu = getattr(self.torch, "npu", None)
        factory = getattr(npu, "NPUGraph", None)
        if not callable(factory):
            return None, {"status": "unsupported_binding", "reason": "torch.npu.NPUGraph unavailable"}
        graph_ctx = getattr(npu, "graph", None)
        if not callable(graph_ctx):
            return None, {"status": "unsupported_binding", "reason": "torch.npu.graph unavailable"}
        attempts = max(1, _GRAPH_CAPTURE_MAX_ATTEMPTS)
        last_reason = "capture_failed"
        for attempt in range(attempts):
            graph = factory()
            pool = self._ensure_graph_pool()
            captured_ok = False
            should_retry = False
            is_oom = False
            outputs: Any = None
            try:
                with _enter_graph_ctx(graph_ctx, graph, pool):
                    outputs = call()
                captured_ok = True
            except TimeoutError:
                raise
            except Exception as exc:
                is_oom = _is_oom_error(exc)
                last_reason = str(exc)[:_REASON_LIMIT]
                # Break traceback frame references to tensors allocated inside the
                # failed capture before graph.reset() calls releasePool().
                if exc.__traceback__ is not None:
                    traceback.clear_frames(exc.__traceback__)
                    exc.__traceback__ = None
                del exc
                should_retry = attempt + 1 < attempts and is_oom
            finally:
                if not captured_ok:
                    # Drop local `outputs` before clearing executor refs and
                    # resetting the graph, so tensors returned by `call()` prior
                    # to an `__exit__` (capture_end) error never stay live.
                    outputs = None
                    # Clear the cached graph pool FIRST (even before cleanup that may
                    # itself raise, e.g. TimeoutError, or on KeyboardInterrupt/SystemExit)
                    # so a wedged mempool is never reused by subsequent aclgraph captures.
                    self._graph_pool = None
                    exc_tb = sys.exc_info()[2]
                    if exc_tb is not None and exc_tb.tb_next is not None:
                        traceback.clear_frames(exc_tb.tb_next)
                    exc_tb = None
                    try:
                        if callable(on_before_retry):
                            on_before_retry()
                    finally:
                        self.release_graph(graph, reclaim_virt_addr=True, full_gc=True)
                        del graph
            if captured_ok:
                self._graph_captures += 1
                return (graph, outputs), {"status": "captured", "case_id": case_id, "mode": "aclgraph"}
            if should_retry:
                gc.collect()
                _empty_device_cache(self.torch, reclaim_virt_addr=True)
                continue
            return None, {"status": "capture_failed", "case_id": case_id,
                          "mode": "aclgraph", "reason": last_reason,
                          **({"over_budget": True, "capture_oom": True, "status_hint": "over_budget"}
                             if is_oom else {})}
        return None, {"status": "capture_failed", "case_id": case_id,
                      "mode": "aclgraph", "reason": last_reason}

    def replay(self, captured: Any) -> Any:
        if not isinstance(captured, tuple) or len(captured) != 2:
            return None
        graph, outputs = captured
        replay = getattr(graph, "replay", None)
        if callable(replay):
            worker = _BENCH_PROGRESS.get().rank
            if worker is not None and worker.operation[0]:
                group, op_index = worker.operation
                worker.call(group, "graph_replay", op_index, replay, sampled=True, device_pending=True)
            else:
                replay()
        return outputs

class InvalidSubgraphSelection(ValueError):
    """The plan does not identify a valid set of timed nodes."""


def topological_order(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Kahn order over stream/wait/data edges; cycles are a hard error."""
    nodes = list(case.get("nodes") or ())
    by_id = {str(node.get("node_id")): node for node in nodes}
    if len(by_id) != len(nodes):
        raise InvalidSubgraphSelection("bench_subgraph_duplicate_node_id")
    indegree = {node_id: 0 for node_id in by_id}
    outgoing: dict[str, list[str]] = {node_id: [] for node_id in by_id}
    for edge in case.get("edges") or ():
        source, target = str(edge["from"]), str(edge["to"])
        if source not in by_id or target not in by_id:
            raise ProfilerUsageError("bench_subgraph_edge_unknown_node")
        outgoing[source].append(target)
        indegree[target] += 1
    ready = [node_id for node_id in by_id if indegree[node_id] == 0]
    ordered: list[dict[str, Any]] = []
    while ready:
        node_id = ready.pop(0)
        ordered.append(by_id[node_id])
        for target in outgoing[node_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if len(ordered) != len(by_id):
        raise ProfilerUsageError("bench_subgraph_cycle_detected")
    return ordered

def is_collective(node: Mapping[str, Any]) -> bool:
    return str(node.get("kind")) == "collective" or str(node.get("op")) in COLLECTIVE_OPS

def _adjacency(case: Mapping[str, Any]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    descendants: dict[str, set[str]] = {
        str(node.get("node_id")): set() for node in case.get("nodes") or ()
    }
    ancestors: dict[str, set[str]] = {node_id: set() for node_id in descendants}
    for edge in case.get("edges") or ():
        source, target = str(edge["from"]), str(edge["to"])
        descendants[source].add(target)
        ancestors[target].add(source)
    return descendants, ancestors

def _included(case: Mapping[str, Any], ordered: Sequence[Mapping[str, Any]]) -> set[str] | None:
    boundary = case.get("timed_boundary") or {}
    if "include" not in boundary:
        return None
    selectors = boundary["include"]
    if not isinstance(selectors, (list, tuple, set, frozenset)) or not selectors:
        raise InvalidSubgraphSelection("bench_subgraph_timed_window_empty")
    included = {str(item) for item in selectors}
    unknown = included - {str(node.get("node_id")) for node in ordered}
    if unknown:
        raise InvalidSubgraphSelection(f"bench_subgraph_include_unknown: {', '.join(sorted(unknown))}")
    return included

def plan_timed_cut(
    case: Mapping[str, Any], ordered: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Cut S0 collectives without hoisting any of them ahead of a producer."""
    included = _included(case, ordered)
    for node in ordered:
        if included is not None and str(node.get("node_id")) in included and is_collective(node):
            raise ProfilerUsageError(f"bench_collective_inside_timed_window: {node.get('node_id')}")
    timed = [dict(node) for node in ordered if not is_collective(node)
             and (included is None or str(node.get("node_id")) in included)]
    if not timed:
        raise ProfilerUsageError("bench_subgraph_timed_window_empty")
    pre, post = _split_around(case, ordered, timed, local=True)
    return {"pre": pre, "timed": timed, "post": post, "include": sorted(included or ())}

def split_timed(
    case: Mapping[str, Any], ordered: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cut = plan_timed_cut(case, ordered)
    return cut["pre"], cut["timed"]

def _reachable(edges: Mapping[str, set[str]], roots: Iterable[str]) -> set[str]:
    seen, pending = set(), list(roots)
    while pending:
        for nxt in edges.get(pending.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                pending.append(nxt)
    return seen

def _joint_split(
    case: Mapping[str, Any], ordered: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split S1 nodes into ``pre`` / ``timed`` / ``post`` around the timed set."""
    include = _included(case, ordered)
    timed = [dict(node) for node in ordered if include is None or str(node.get("node_id")) in include]
    if not timed:
        raise InvalidSubgraphSelection("bench_subgraph_timed_window_empty")
    pre, post = _split_around(case, ordered, timed)
    return pre, timed, post

def _split_around(
    case: Mapping[str, Any], ordered: Sequence[Mapping[str, Any]],
    timed: Sequence[Mapping[str, Any]], *, local: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    timed_ids = {str(node.get("node_id")) for node in timed}
    adj_down, adj_up = _adjacency(case)
    descendants, ancestors = _reachable(adj_down, timed_ids), _reachable(adj_up, timed_ids)
    pre: list[dict[str, Any]] = []
    post: list[dict[str, Any]] = []
    for node in ordered:
        node_id = str(node.get("node_id"))
        if node_id in timed_ids:
            continue
        if local and node_id not in ancestors and node_id not in descendants and not is_collective(node):
            continue
        if node_id in descendants and node_id in ancestors:
            if local and is_collective(node):
                raise ProfilerUsageError(f"bench_collective_splits_local_chain: {node_id}")
            raise ProfilerUsageError(f"bench_subgraph_non_convex_cut:{node_id}")
        (post if node_id in descendants else pre).append(dict(node))
    return pre, post

def _data_upstream(case: Mapping[str, Any]) -> dict[str, list[str]]:
    upstream: dict[str, list[str]] = {}
    for edge in case.get("edges") or ():
        if str(edge.get("kind") or "data") == "data":
            upstream.setdefault(str(edge["to"]), []).append(str(edge["from"]))
    return upstream

def _detach(value: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(_detach(item) for item in value)
    if isinstance(value, list):
        return [_detach(item) for item in value]
    if value is None or isinstance(value, (str, bytes, bool, int, float)):
        return value
    detach = getattr(value, "detach", None)
    detached = detach() if callable(detach) else value
    clone = getattr(detached, "clone", None)
    snapshot = clone() if callable(clone) else None
    if snapshot is None or snapshot is value or snapshot is detached:
        raise ProfilerUsageError("bench_subgraph_snapshot_unavailable")
    return snapshot

def _output_snapshot(executor: Any, nodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outputs = getattr(executor, "outputs", None)
    if not isinstance(outputs, Mapping):
        return {}
    return {str(node.get("node_id")): _detach(outputs.get(str(node.get("node_id"))))
            for node in nodes}

def _same_shape_dtype(left: Any, right: Any) -> bool:
    left_shape, right_shape = getattr(left, "shape", None), getattr(right, "shape", None)
    if left_shape is not None and right_shape is not None and tuple(left_shape) != tuple(right_shape):
        return False
    left_dtype, right_dtype = getattr(left, "dtype", None), getattr(right, "dtype", None)
    return left_dtype is None or right_dtype is None or left_dtype == right_dtype


def _same_outputs(left: Any, right: Any, torch: Any) -> bool | None:
    if left is None and right is None:
        return None
    if (left is None) != (right is None):
        return False
    if isinstance(left, (tuple, list)) or isinstance(right, (tuple, list)):
        if not (isinstance(left, (tuple, list)) and isinstance(right, (tuple, list))):
            return False
        if len(left) != len(right):
            return False
        results = [_same_outputs(a, b, torch) for a, b in zip(left, right, strict=True)]
        if any(result is False for result in results):
            return False
        return True if any(result is True for result in results) else None
    if not _same_shape_dtype(left, right):
        return False
    allclose = getattr(torch, "allclose", None)
    try:
        if callable(allclose):
            return bool(allclose(left, right, rtol=_ALLCLOSE_TOL, atol=_ALLCLOSE_TOL))
        return bool(left == right)
    except TimeoutError:
        raise
    except (TypeError, ValueError) as exc:
        _dfx_trace.record_degraded("subgraph_output_compare_incomparable", f"{type(exc).__name__}: {exc}")
        return False

def _cold_ring_capable(node: Mapping[str, Any]) -> bool:
    if str(node.get("kind")) == "boundary" or str(node.get("builder")) == _GRAPH_BOUNDARY_BUILDER:
        return False
    return supports_cold_ring(node)

class OperatorExecutor:
    """Per-case operator closure scope with data-edge output passing."""

    def __init__(self, torch: Any, context: Mapping[str, Any]) -> None:
        self.torch = torch
        self.context = context
        self.built: dict[tuple[str, bool], Callable[[], Any]] = {}
        self.outputs: dict[str, Any] = {}
        self.execution_plan: ExecutionPlan | None = None
        self._op_indexes: dict[str, int] = {}
        self._live_inputs: dict[str, Any] = {"tensors": ()}
        if isinstance(self.context, dict):
            self.context["_live_inputs"] = self._live_inputs
            self.context["_hot_arena"] = {"sub_offset": 0}

    def begin_case(self, case: Mapping[str, Any]) -> None:
        self.reset()
        self.context["_actual_shape"] = {}
        self._op_indexes = {str(node["node_id"]): index for index, node in enumerate(case.get("nodes") or ())}
        ckey = case.get("canonical_key")
        strides = case.get("strides") or (ckey.get("strides") if isinstance(ckey, Mapping) else None)
        if isinstance(self.context, dict):
            ck_map = ckey if isinstance(ckey, Mapping) else {}
            raw_arch = next(
                (
                    arch for arch in (
                        str(case.get("soc_arch") or "").strip().upper(),
                        str(ck_map.get("soc_arch") or "").strip().upper(),
                    )
                    if arch and arch != "UNKNOWN"
                ),
                "",
            )
            if not raw_arch:
                for raw_sku in (case.get("sku"), ck_map.get("sku")):
                    inferred = infer_soc_arch(str(raw_sku or "").strip())
                    if inferred and inferred.upper() != "UNKNOWN":
                        raw_arch = inferred.upper()
                        break
            if raw_arch:
                self.context["soc_arch"] = raw_arch
        single_node_case = len(case.get("nodes") or ()) <= 1
        self.context["_case_meta"] = {
            "model_id": case.get("model_id"), "layer_idx": case.get("layer_idx", -1),
            "phase": case.get("phase"), "batch": case.get("batch"),
            "boundary": case.get("boundary"),
            **({"dtypes": (case.get("canonical_key") or {}).get("dtypes")} if single_node_case else {}),
            "strides": strides if isinstance(strides, Mapping) else None,
            "work_flops": case.get("work_flops") if single_node_case else None,
            "work_bytes": case.get("work_bytes") if single_node_case else None,
        }

    def build(self, node: Mapping[str, Any], *, hot: bool = False) -> Callable[[], Any]:
        node_id = str(node.get("node_id") or "")
        key = (node_id, bool(hot))
        if key not in self.built:
            prev = self.context.get("_active_node_id")
            self.context["_active_node_id"] = node_id
            if hot and isinstance(self.context.get("_hot_arena"), dict):
                self.context["_hot_arena"]["invocation_bytes"] = 0
            try:
                context = self.context
                if self.execution_plan is not None and is_collective(node):
                    rank = int(context.get("rank") or 0)
                    group_id = node_group_for_rank(self.execution_plan, node_id, rank)
                    handle = _compiled_handle(context["groups"], group_id)
                    context["_compiled_collective_group"] = handle
                try:
                    self.built[key] = build_operator_enqueue(self.torch, node, context, hot=hot)
                finally:
                    context.pop("_compiled_collective_group", None)
            finally:
                self.context.pop("_active_node_id", None) if prev is None else self.context.__setitem__("_active_node_id", prev)
        return self.built[key]

    def launch(self, node: Mapping[str, Any], upstream: Sequence[Any] = (), *, hot: bool = False) -> Any:
        node_id = str(node.get("node_id"))
        inputs = list(upstream)
        if str(node.get("kind")) == "boundary" or str(node.get("builder")) == _GRAPH_BOUNDARY_BUILDER:
            self.outputs[node_id] = inputs[0] if inputs else None
            return self.outputs[node_id]
        self._live_inputs["tensors"] = tuple(inputs)
        try:
            enqueue = self.build(node, hot=hot)
            worker = _BENCH_PROGRESS.get().rank
            if worker is not None and is_collective(node):
                group = self._collective_group(node, worker.rank)
                op_index = self._op_indexes.get(node_id)
                worker.operation = (group, op_index)
                output = worker.call(group, "collective", op_index, enqueue, sampled=True, device_pending=True)
            else:
                output = enqueue()
        finally:
            self._live_inputs["tensors"] = ()
        self.outputs[node_id] = output
        return output

    def _collective_group(self, node: Mapping[str, Any], rank: int) -> str:
        if self.execution_plan is not None:
            return node_group_for_rank(self.execution_plan, str(node["node_id"]), rank) or "world"
        return _explicit_node_group_name(node)

    def upstream(self, node_ids: Iterable[str]) -> list[Any]:
        return [self.outputs[node_id] for node_id in node_ids if node_id in self.outputs]

    def supply_boundary(self, node: Mapping[str, Any]) -> Any:
        name = require_declared_dtype(node).lower()
        dtype = torch_dtype(self.torch, name)
        if dtype is None:
            raise ProfilerUsageError(f"bench_boundary_dtype_unavailable: {name!r}")
        shape = node.get("shape") if isinstance(node.get("shape"), Mapping) else {}
        tokens, width = shape.get("tokens"), shape.get("width")
        m, n, k = shape.get("m"), shape.get("n"), shape.get("k")
        dims: tuple[int, ...] | None = None
        if _positive_dim(tokens) and _positive_dim(width):
            dims = (int(tokens), int(width))
        elif _positive_dim(m) and _positive_dim(k):
            dims = (int(m), int(k))
        elif _positive_dim(m) and _positive_dim(n):
            dims = (int(m), int(n))
        element = int(ELEMENT_BYTES.get(name, 2))
        if dims is None:
            nbytes = next((value for value in (
                node.get("nbytes"), node.get("bytes"), shape.get("bytes"), shape.get("nbytes"),
            ) if _positive_dim(value)), None)
            dims = (max(1, int(nbytes) // element) if nbytes else max(1, BOUNDARY_BYTES // element),)
        tensor = self.torch.zeros(*dims, dtype=dtype, device=device_of(self.context))
        self.outputs[str(node.get("node_id"))] = tensor
        return tensor

    def reset(self) -> None:
        self.built.clear()
        self.outputs.clear()
        ring = self.context.get("ring") if isinstance(self.context, dict) else None
        release_hot = getattr(ring, "release_hot", None)
        if callable(release_hot):
            release_hot()
        allocated = getattr(ring, "allocated_bytes", 0) if getattr(ring, "allocated", False) else 0
        if isinstance(self.context, dict):
            self.context["_byte_ledger"] = {"peak_bytes": int(allocated or 0)}
            self.context["_hot_arena"] = {"sub_offset": 0}
            self.context.pop("_cold_coverage", None)
            self.context.pop("_single_slot_l2_flush_required", None)
        self.context.pop("_case_meta", None)

def _positive_dim(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0

def _dist_ready(context: Mapping[str, Any] | None) -> bool:
    return bool(isinstance(context, Mapping) and context.get("dist") is not None
                and context.get("dist_initialized"))

def _upstream(executor: Any, node_id: str, upstream: Mapping[str, list[str]]) -> list[Any]:
    producers = upstream.get(node_id, ())
    outputs = getattr(executor, "outputs", None)
    if (
        producers
        and isinstance(outputs, Mapping)
        and any(outputs.get(producer) is None for producer in producers)
    ):
        raise ProfilerUsageError(f"bench_subgraph_missing_upstream:{node_id}")
    getter = getattr(executor, "upstream", None)
    return getter(producers) if callable(getter) else []

def _launch(executor: Any, node: Mapping[str, Any], upstream: Sequence[Any], *, hot: bool = False) -> Any:
    if hot:
        return executor.launch(node, upstream, hot=True)
    return executor.launch(node, upstream) if upstream else executor.launch(node)

def _run_pre(executor: Any, pre: Sequence[Mapping[str, Any]], upstream: Mapping[str, list[str]]) -> list[str]:
    executed: list[str] = []
    for node in pre:
        node_id = str(node.get("node_id"))
        supply = getattr(executor, "supply_boundary", None)
        if is_collective(node) and not _dist_ready(getattr(executor, "context", None)) and callable(supply):
            supply(node)
        else:
            _launch(executor, node, _upstream(executor, node_id, upstream))
        executed.append(node_id)
    return executed

def _begin_case(executor: Any, case: Mapping[str, Any]) -> None:
    begin = getattr(executor, "begin_case", None)
    if callable(begin):
        begin(case)

def _normalized_modes(modes: Any) -> list[str]:
    if not modes:
        return list(DEFAULT_EXECUTION_MODES)
    values = [str(mode) for mode in modes]
    if any(mode not in EXECUTION_MODES for mode in values):
        raise ProfilerUsageError("bench_subgraph_execution_mode_invalid")
    return values

def resolve_case_execution_modes(case: Mapping[str, Any], plan_modes: Any = None) -> list[str]:
    """Enforce ``FULL_DECODE_ONLY``: prefill and fabric run eager; decode includes aclgraph."""
    if case.get("execution_modes"):
        return _normalized_modes(case["execution_modes"])
    modes = _normalized_modes(plan_modes)
    eager_only = str(case.get("phase") or "").strip().lower() == "prefill" or str(case.get("kind") or "") == "fabric"
    return ["eager"] if eager_only and "eager" in modes else modes

def _check_host_fallback(timing: Mapping[str, Any] | None, ctx: Mapping[str, Any]) -> None:
    if timing and not ctx.get("allow_cpu_smoke") and (
        timing.get("timer_source") == "perf_counter_host_fallback" or "host_fallback" in (timing.get("modes") or {})
    ):
        raise ProfilerUsageError("bench_host_fallback_forbidden")

def _case_participating_ranks(
    case: Mapping[str, Any], *, world_size: int | None = None
) -> tuple[int, ...]:
    direct = _rank_sequence(case.get("group_ranks")) or _rank_sequence(case.get("participants"))
    if direct:
        return direct
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    placement = _rank_sequence(key.get("ordered_rank_placement"))
    if placement:
        return placement
    ws = int(world_size) if isinstance(world_size, int) and not isinstance(world_size, bool) and world_size > 1 else 0
    if ws <= 1:
        return ()
    covered: set[int] = set()
    found_subset = False
    for node in case.get("nodes") or ():
        if not isinstance(node, Mapping) or not is_collective(node):
            continue
        node_ranks = _rank_sequence(node.get("group_ranks")) or _rank_sequence(node.get("participants"))
        if not node_ranks:
            continue
        cosets = _cosets_for_ranks(node_ranks, ws, spmd=True)
        union = {rk for grp in cosets for rk in grp}
        if union and len(union) < ws:
            covered.update(union)
            found_subset = True
    return tuple(sorted(covered)) if found_subset else ()


def _case_group(case: Mapping[str, Any], runtime: Any, executor: Any) -> Any:
    ctx = getattr(executor, "context", None) or {}
    groups = ctx.get("groups") if isinstance(ctx.get("groups"), Mapping) else getattr(runtime, "groups", None)
    if not isinstance(groups, Mapping):
        return None
    ranks = _case_participating_ranks(case)
    name = str(case.get("group") or case.get("tier") or case.get("route") or "")
    explicit_case_name = _explicit_case_group_name(case)
    sig = ",".join(str(r) for r in ranks) if ranks and len(ranks) > 1 else ""
    if sig:
        for prefix in (name, explicit_case_name, "group"):
            if prefix and f"{prefix}@{sig}" in groups:
                return groups[f"{prefix}@{sig}"]
    for node in case.get("nodes") or ():
        if not isinstance(node, Mapping):
            continue
        node_ranks = _rank_sequence(node.get("group_ranks")) or _rank_sequence(node.get("participants"))
        node_sig = ",".join(str(r) for r in node_ranks) if len(node_ranks) > 1 else sig
        if node_sig:
            n_name = _explicit_node_group_name(node)
            if n_name and f"{n_name}@{node_sig}" in groups:
                return groups[f"{n_name}@{node_sig}"]
    return groups.get(name) if name else None


def _compiled_handle(groups: Mapping[str, Any], group_id: str | None) -> Any:
    handle = groups.get(group_id, _GroupState.NO_GROUP)
    if handle is None or isinstance(handle, _GroupState):
        raise ProfilerUsageError(f"bench_collective_group_missing: {group_id}")
    return handle


def _prepare_nodes(executor: OperatorExecutor, nodes: Sequence[Mapping[str, Any]]) -> None:
    for node in nodes:
        if node.get("kind") == "boundary" or node.get("builder") == _GRAPH_BOUNDARY_BUILDER:
            continue
        executor.build(node)
        shapes = executor.context["_actual_shape"].get("node_shapes", {})
        shape = shapes.get(str(node["node_id"]))
        reason = _node_shape_problem(node, shape)
        if shape is not None and reason is not None:
            raise ProfilerUsageError(f"bench_subgraph_actual_shape_{reason}:{node['node_id']}")


def _make_probe_reducer(runtime: Any, executor: Any, *, group: Any = None, group_id: str = "world") -> Callable[[float], float] | None:
    ctx = getattr(executor, "context", None) or {}
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if dist is None and isinstance(ctx, Mapping):
        dist = ctx.get("dist")
    initialized = bool(
        (getattr(runtime, "initialized", False) if runtime is not None else False)
        or (isinstance(ctx, Mapping) and ctx.get("dist_initialized"))
    )
    red = getattr(getattr(dist, "ReduceOp", None), "MAX", None)
    if not (
        initialized
        and dist is not None
        and red is not None
        and callable(getattr(dist, "all_reduce", None))
        and callable(getattr(executor.torch, "tensor", None))
    ):
        return None
    def _reduce(val: float) -> float:
        buf = executor.torch.tensor([float(val)], dtype=getattr(executor.torch, FLOAT32_NAME, None), device=device_of(getattr(executor, "context", {})))
        options = {"group": group} if group is not None else {}
        rank_call(group_id, "probe_reduce", None, dist.all_reduce, buf, op=red, sampled=True, **options)
        item = getattr(buf, "item", None)
        return float(item()) if callable(item) else float(val)
    return _reduce

def _make_collective_rendezvous(
    runtime: Any, executor: Any, *, group: Any = None, group_id: str = "world"
) -> Callable[[], Any] | None:
    """Build an asynchronous same-stream 1-element all_reduce device rendezvous."""
    ctx = getattr(executor, "context", None) or {}
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if dist is None and isinstance(ctx, Mapping):
        dist = ctx.get("dist")
    initialized = bool(
        (getattr(runtime, "initialized", False) if runtime is not None else False)
        or (isinstance(ctx, Mapping) and ctx.get("dist_initialized"))
    )
    torch_obj = getattr(executor, "torch", None)
    all_reduce = getattr(dist, "all_reduce", None) if dist is not None else None
    zeros_fn = getattr(torch_obj, "zeros", None) if torch_obj is not None else None
    tensor_fn = getattr(torch_obj, "tensor", None) if torch_obj is not None else None
    if not (initialized and callable(all_reduce) and (callable(zeros_fn) or callable(tensor_fn))):
        return None
    dtype = getattr(torch_obj, "int32", None) or getattr(torch_obj, FLOAT32_NAME, None)
    dev = device_of(ctx if isinstance(ctx, Mapping) else {})
    if callable(zeros_fn):
        sync_buf = zeros_fn(1, dtype=dtype, device=dev)
    else:
        sync_buf = tensor_fn([0], dtype=dtype, device=dev)

    def _rendezvous() -> Any:
        options = {"group": group} if group is not None else {}
        return rank_call(group_id, "hccl_barrier_wait", None, all_reduce, sync_buf, sampled=True, device_pending=True, **options)

    return _rendezvous


def _run_protocol(
    protocol: Any, fn: Callable[[], Any], *, case_id: str, run_kwargs: Mapping[str, Any]
) -> Any:
    bench_stage("profile_capture")
    result = protocol.run(fn, case_id=case_id, **run_kwargs)
    _ack_device_work()
    return result


def _capture_and_time_graph(
    executor: Any, runtime: Any, protocol: Any, case: Mapping[str, Any],
    timed: Sequence[Mapping[str, Any]], launch_fn: Callable[[], list[Any]],
    run_kwargs: Mapping[str, Any], *, preserve_post_outputs: bool = False,
) -> tuple[Any, dict[str, Any], bool, bool]:
    reference = launch_fn()
    try:
        ref_outputs = [_detach(value) for value in reference]
        ref_snapshot = _output_snapshot(executor, timed) if all(value is None for value in ref_outputs) else {}
    except TimeoutError:
        raise
    except Exception as exc:
        return None, {"status": "snapshot_failed", "reason": str(exc)[:_REASON_LIMIT],
                      "policy": DECODE_GRAPH_POLICY}, False, False
    del reference
    runtime.synchronize()
    timed_ids = [str(node.get("node_id")) for node in timed]
    if len(timed_ids) != len(ref_outputs):
        raise ValueError("timed node and reference output counts differ")
    post_restore: dict[str, Any] = {}
    if preserve_post_outputs:
        for nid, value in zip(timed_ids, ref_outputs, strict=True):
            if value is not None:
                post_restore[nid] = value
        for nid, value in ref_snapshot.items():
            if value is not None and nid not in post_restore:
                post_restore[nid] = value

    def _clear_timed_outputs() -> None:
        exec_outputs = getattr(executor, "outputs", None)
        if isinstance(exec_outputs, dict):
            for nid in timed_ids:
                exec_outputs.pop(nid, None)

    bench_stage("profile_capture")
    if isinstance(runtime, TorchJointRuntime):
        captured, receipt = runtime.capture(
            launch_fn, f"{case.get('case_id')}.aclgraph", on_before_retry=_clear_timed_outputs
        )
    else:
        captured, receipt = runtime.capture(launch_fn, f"{case.get('case_id')}.aclgraph")
    was_captured = captured is not None
    graph = None
    agree = False
    replay_outputs = None
    replay_fn: Callable[[], Any] | None = None
    cap_ref: Any = None
    try:
        if captured is not None:
            replay_outputs = runtime.replay(captured)
            runtime.synchronize()
        comparisons: list[bool | None] = []
        if isinstance(replay_outputs, (list, tuple)):
            if len(ref_outputs) != len(replay_outputs):
                comparisons = [False]
            else:
                comparisons = [
                    _same_outputs(a, b, executor.torch)
                    for a, b in zip(ref_outputs, replay_outputs, strict=True)
                ]
            if comparisons and all(item is None for item in comparisons):
                outputs = getattr(executor, "outputs", {})
                comparisons = [_same_outputs(value, outputs.get(nid), executor.torch) for nid, value in ref_snapshot.items()]
        agree = bool(any(item is True for item in comparisons) and not any(item is False for item in comparisons))
        ref_outputs.clear()
        ref_snapshot.clear()
        replay_outputs = None
        graph_kwargs = {**run_kwargs, "captured": True}
        if captured is not None:
            cap_ref = captured

            def _replay() -> Any:
                return runtime.replay(cap_ref)

            replay_fn = _replay
            graph = _run_protocol(
                protocol, replay_fn, case_id=f"{case.get('case_id')}.aclgraph", run_kwargs=graph_kwargs
            )
    finally:
        # Teardown order for O(1) NPU graph pool release: sync device, drop ALL
        # strong refs to graph-pool outputs (including executor.outputs & closure),
        # break cycles via gc.collect(), THEN reset graph & flush device cache.
        ref_outputs.clear()
        ref_snapshot.clear()
        replay_outputs = None
        replay_fn = None
        cap_ref = None
        graph_obj = captured[0] if isinstance(captured, tuple) and captured else None
        captured = None
        sync = getattr(runtime, "synchronize", None)
        try:
            if callable(sync):
                try:
                    sync()
                except TimeoutError:
                    raise
                except (RuntimeError, OSError, AttributeError) as exc:
                    _dfx_trace.record_degraded("npu_graph_teardown_sync_failed", f"{type(exc).__name__}: {exc}")
        finally:
            _clear_timed_outputs()
            if preserve_post_outputs and post_restore:
                exec_outputs = getattr(executor, "outputs", None)
                if isinstance(exec_outputs, dict):
                    exec_outputs.update(post_restore)
            post_restore.clear()
            if graph_obj is not None:
                exc_tb = sys.exc_info()[2]
                if exc_tb is not None and exc_tb.tb_next is not None:
                    traceback.clear_frames(exc_tb.tb_next)
                captures_so_far = int(getattr(runtime, "_graph_captures", 0) or 0)
                need_full_gc = (
                    exc_tb is not None
                    or (captures_so_far > 0 and captures_so_far % _GRAPH_GC_INTERVAL == 0)
                )
                exc_tb = None
                gc.collect() if need_full_gc else gc.collect(0)
                reset_graph = getattr(graph_obj, "reset", None)
                if callable(reset_graph):
                    try:
                        reset_graph()
                    except TimeoutError:
                        raise
                    except (RuntimeError, OSError, AttributeError) as exc:
                        _dfx_trace.record_degraded(
                            "npu_graph_teardown_reset_failed", f"{type(exc).__name__}: {exc}"
                        )
                graph_obj = None
                ctx_map = getattr(executor, "context", None)
                torch_npu = ctx_map.get("torch_npu") if isinstance(ctx_map, Mapping) else None
                _empty_device_cache(getattr(executor, "torch", None), torch_npu, reclaim_virt_addr=True)
    ok = bool(was_captured and agree and isinstance(graph, Mapping) and (graph.get("qualified") is True))
    return graph, {**dict(receipt), "policy": DECODE_GRAPH_POLICY}, agree, ok

def _node_shape_problem(
    node: Mapping[str, Any], actual: Mapping[str, Any] | None
) -> str | None:
    """Validate recorded actual_shape against declared node shape.

    Normalizes mathematically invariant absorbed-MLA projections (physical
    ``kv_heads=1`` single compressed ``c_kv`` backing vs logical pre-absorption
    ``kv_heads`` and latent/rope/unabsorbed ``head_dim``) while preserving
    strict mismatch detection for every real geometry divergence.
    """
    if actual is None:
        return "missing"
    requested = shape_of(node)
    builder = str(node.get("builder") or node.get("op") or "").strip()
    if builder != "absorbed_mla":
        if "bytes" in requested and actual.get("actual_bytes") is not None:
            actual = {**actual, "bytes": actual["actual_bytes"]}
        return shape_evidence_problem(requested, actual)
    actual_cmp = dict(actual)
    req_kv_heads = requested.get("kv_heads")
    if (
        _positive_dim(req_kv_heads)
        and actual_cmp.get("kv_heads") == 1
        and actual_cmp.get("single_backing") is True
    ):
        actual_cmp["kv_heads"] = int(req_kv_heads)
    req_hd = requested.get("head_dim")
    latent = actual_cmp.get("latent")
    rope = actual_cmp.get("rope")
    act_hd = actual_cmp.get("head_dim")
    if _positive_dim(req_hd) and _positive_dim(latent) and _positive_dim(rope):
        lat_i, rope_i, req_hd_i = int(latent), int(rope), int(req_hd)
        if act_hd in {lat_i, lat_i + rope_i} and (
            req_hd_i in {lat_i, lat_i + rope_i}
            or (req_hd_i < lat_i and lat_i % req_hd_i == 0)
        ):
            actual_cmp["head_dim"] = req_hd_i
    return shape_evidence_problem(requested, actual_cmp)


def _with_node_shapes(
    executor: Any, timed: Sequence[Mapping[str, Any]], record: dict[str, Any],
) -> dict[str, Any]:
    context = getattr(executor, "context", None) or {}
    actual = context.get("_actual_shape") or {}
    recorded = actual.get("node_shapes") or {}
    timed_ids = record.get("timed_nodes") or []
    shapes = {node_id: recorded[node_id] for node_id in timed_ids if node_id in recorded}
    record["node_shapes"] = shapes
    primary = shapes.get(timed_ids[0]) if timed_ids else None
    if primary is not None:
        record["actual_shape"] = primary
    for node in timed:
        node_id = str(node.get("node_id"))
        shape = shapes.get(node_id)
        reason = _node_shape_problem(node, shape)
        if reason is not None:
            record["shape_qualified"] = False
            if record.get("status") == "ok":
                record.update(status="unqualified", qualified=False,
                              reason=f"bench_subgraph_actual_shape_{reason}:{node_id}")
            break
    return record

def _allow_hot_control(
    ctx: Mapping[str, Any], cap_bytes: int, ws_bytes: int, ring_single_slot: bool
) -> bool:
    if ctx.get("_single_slot_l2_flush_required") or ring_single_slot:
        return False
    if cap_bytes > 0:
        ledger = ctx.get("_byte_ledger")
        live = (
            int(ledger.get("persistent_bytes", ledger.get("peak_bytes", 0)) or 0)
            if isinstance(ledger, Mapping)
            else 0
        )
        if live + ws_bytes > cap_bytes:
            return False
    return True


def execute_local_case(
    executor: OperatorExecutor, case: Mapping[str, Any], protocol: Any,
    *, runtime: Any = None, execution_modes: Any = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Run one S0 case: prefill in eager, decode with optional FULL_DECODE_ONLY aclgraph."""
    _begin_case(executor, case)
    modes = resolve_case_execution_modes(case, execution_modes)
    ordered = topological_order(case)
    cut, upstream = plan_timed_cut(case, ordered), _data_upstream(case)
    executed_pre = _run_pre(executor, cut["pre"], upstream)
    synchronize = getattr(getattr(executor.torch, "npu", None), "synchronize", None)
    if callable(synchronize):
        synchronize()
    ctx = getattr(executor, "context", None) or {}
    ring = ctx.get("ring")
    ring_ready = bool(ring is not None and getattr(ring, "allocated", False) and any(_cold_ring_capable(n) for n in cut["timed"]))
    timed_nodes = [dict(n, cold_ring=True) if ring_ready and _cold_ring_capable(n) else n for n in cut["timed"]]
    if isinstance(executor, OperatorExecutor) and executor.execution_plan is not None:
        _prepare_nodes(executor, timed_nodes)
    base_kwargs: dict[str, Any] = {"kind": "operator", "nbytes": int(case.get("work_bytes") or 0)}
    if len(timed_nodes) > 1:
        base_kwargs["multi_op"] = True
    if ctx.get("blocker") is not None:
        base_kwargs.update({"blocker": ctx["blocker"], "blocker_receipt": ctx.get("blocker_receipt")})
    timing = None
    if "eager" in modes:
        eager_kw = dict(base_kwargs)
        local_flush_op = None
        toggled_flush = False
        prev_explicit_flush = bool(ctx.get("explicit_l2_flush")) if isinstance(ctx, dict) else False
        if ring_ready:
            cap_bytes = int((ctx.get("budget") or {}).get("cap_bytes") or 0)
            ring_bytes = int(getattr(ring, "allocated_bytes", 0) or 0)
            ws_bytes = estimate_working_set_bytes(case)
            ring_plan = ctx.get("ring_plan") or getattr(ring, "plan", None) or {}
            ring_single_slot = bool(
                ring_plan.get("single_slot_fallback")
                or ring_plan.get("explicit_l2_flush_required")
                or int(ring_plan.get("slots") or 0) == 1
                or (cap_bytes > 0 and ws_bytes * 2 + ring_bytes > cap_bytes >= ws_bytes + ring_bytes)
            )
            needs_single_slot_flush = ring_single_slot or (
                cap_bytes > 0
                and ws_bytes * 2 + ring_bytes > cap_bytes >= ws_bytes + ring_bytes
            )
            if not ctx.get("explicit_l2_flush") and needs_single_slot_flush:
                l2_bytes = int(ring_plan.get("l2_bytes") or ctx.get("l2_bytes") or 0)
                ordinal = int((ctx.get("device") or {}).get("ordinal") or 0)
                flush_cap = max(0, cap_bytes - ring_bytes - ws_bytes) if cap_bytes > 0 else 0
                if l2_bytes > 0 and (cap_bytes == 0 or flush_cap > 0):
                    local_flush_op = make_l2_flush_op(
                        executor.torch, l2_bytes, ordinal, cap_bytes=flush_cap
                    )
                    if callable(local_flush_op) and isinstance(ctx, dict):
                        ctx["explicit_l2_flush"] = True
                        toggled_flush = True

            eager_kw["cold_ring"] = ring
            if _allow_hot_control(ctx, cap_bytes, ws_bytes, ring_single_slot):
                eager_kw["hot_enqueue"] = lambda: [
                    _launch(executor, n, _upstream(executor, str(n.get("node_id")), upstream), hot=True)
                    for n in timed_nodes
                ][-1]
                eager_kw["hot_control_allowed"] = lambda: _allow_hot_control(
                    ctx, cap_bytes, ws_bytes, ring_single_slot
                )

        def eager_step() -> Any:
            return [_launch(executor, n, _upstream(executor, str(n.get("node_id")), upstream)) for n in timed_nodes][-1]

        try:
            if callable(local_flush_op):
                eager_kw["pre_repeat"] = local_flush_op
            timing = _run_protocol(
                protocol, eager_step, case_id=str(case.get("case_id")), run_kwargs=eager_kw
            )
        finally:
            if toggled_flush and isinstance(ctx, dict):
                ctx["explicit_l2_flush"] = prev_explicit_flush
        _check_host_fallback(timing, ctx)
    npu = getattr(executor.torch, "npu", None)
    graph_rt = None
    if runtime is not None and (not isinstance(runtime, TorchJointRuntime) or runtime.graph_available):
        graph_rt = runtime
    elif callable(getattr(npu, "NPUGraph", None)) and callable(getattr(npu, "graph", None)):
        cached_rt = ctx.get("_graph_runtime") if isinstance(ctx, dict) else None
        if isinstance(cached_rt, TorchJointRuntime) and cached_rt.torch is executor.torch:
            graph_rt = cached_rt
        else:
            graph_rt = TorchJointRuntime(executor.torch)
            if isinstance(ctx, dict):
                ctx["_graph_runtime"] = graph_rt
    aclgraph, capture_receipt, agree, graph_ran, graph_ok = None, {"status": "skipped", "mode": "eager", "policy": DECODE_GRAPH_POLICY}, None, False, True
    if "aclgraph" in modes and graph_rt is not None:
        graph_ran, use_hot = True, isinstance(executor, OperatorExecutor)

        def launch_static() -> list[Any]:
            return [_launch(executor, n, _upstream(executor, str(n.get("node_id")), upstream), hot=use_hot) for n in cut["timed"]]

        aclgraph, capture_receipt, agree, graph_ok = _capture_and_time_graph(
            executor, graph_rt, protocol, case, cut["timed"], launch_static, base_kwargs,
            preserve_post_outputs=bool(cut["post"]),
        )
        _check_host_fallback(aclgraph, ctx)
    elif "aclgraph" in modes and timing is None:
        graph_ran, graph_ok, capture_receipt = True, False, {"status": "unsupported_binding", "mode": "aclgraph", "policy": DECODE_GRAPH_POLICY}
    unsupported = capture_receipt.get("status") == "unsupported_binding" and timing is None
    executed_post = [] if unsupported else _run_pre(executor, cut["post"], upstream)
    primary = timing if timing is not None else aclgraph
    eager_q = bool(timing.get("qualified", False) and timing.get("timer_source") != "perf_counter_host_fallback") if timing is not None else True
    eager_status_ok = (timing.get("qualified") is True) if isinstance(timing, Mapping) else True
    status_ok = graph_ok if graph_ran else eager_status_ok
    if graph_ran and graph_ok and not eager_q:
        primary = aclgraph
    out: dict[str, Any] = {
        "case_id": str(case.get("case_id")), "status": "unsupported_binding" if unsupported else "ok" if status_ok else "unqualified",
        "split": str(case.get("split") or "train"), "archetype": case.get("archetype"),
        "execution_modes": modes, "graph_policy": DECODE_GRAPH_POLICY, "eager_ran": timing is not None,
        "timed_nodes": [str(node.get("node_id")) for node in cut["timed"]],
        "cut_nodes": executed_pre + executed_post, "pre_nodes": executed_pre, "post_nodes": executed_post,
        "single_rank_boundary_tensors": any(is_collective(node) for node in cut["pre"]) and not _dist_ready(ctx),
        "timing": timing if timing is not None else primary, "capture": capture_receipt,
        **({"minimum_ms": primary["minimum_ms"], "startup_ms": 0.0}
           if primary is not None and "minimum_ms" in primary else {}),
        "validated": timing is not None or bool(agree), "qualified": bool((aclgraph or {}).get("qualified", False) and graph_ok) if graph_ran else eager_q,
    }
    if graph_ran:
        out.update({"aclgraph": aclgraph, "outputs_agree": agree})
        if capture_receipt.get("over_budget") is True:
            out.update(status="over_budget", qualified=False, reason=capture_receipt.get("reason"))
    return _with_node_shapes(executor, cut["timed"], out)

def _run_joint_cut(
    executor: OperatorExecutor, nodes: Sequence[Mapping[str, Any]],
    upstream: Mapping[str, list[str]], runtime: Any,
) -> list[str]:
    executed = []
    for node in nodes:
        node_id = str(node["node_id"])
        _launch(executor, node, _upstream(executor, node_id, upstream))
        if is_collective(node):
            runtime.synchronize()
        executed.append(node_id)
    return executed


def execute_joint_case(
    executor: OperatorExecutor, case: Mapping[str, Any], protocol: Any, runtime: Any,
    *, execution_modes: Any = None, blocker: Any = None,
    blocker_receipt: Mapping[str, Any] | None = None,
    execution_plan: ExecutionPlan | None = None,
) -> dict[str, Any]:
    """Run one S1 case: prefill in eager, decode in eager + FULL_DECODE_ONLY aclgraph."""
    ctx = getattr(executor, "context", None) or {}
    modes = resolve_case_execution_modes(case, execution_modes)
    world_size = int(ctx.get("world_size") or getattr(runtime, "world_size", 1) or 1)
    rank = int(ctx.get("rank") if ctx.get("rank") is not None else getattr(runtime, "rank", 0))
    if execution_plan is None:
        wire_case = case if "canonical_key" in case else {**case, "canonical_key": {}}
        execution_plan = compile_wire_case(
            wire_case, world_size, stage="s1_joint", caps=BackendCapabilities(),
            declaration={"protocol_version": "profiler-collective-plan/2"},
        )
    case_ranks = execution_plan.case_ranks
    if case_ranks and world_size > 1 and rank not in case_ranks:
        return {
            "case_id": str(case.get("case_id")),
            "status": "skipped_non_participant",
            "non_participant": True,
            "participating_ranks": list(case_ranks),
            "rank": int(rank),
            "split": str(case.get("split") or "train"),
            "execution_modes": modes,
            "graph_policy": DECODE_GRAPH_POLICY,
            "timed_nodes": [],
            "cut_nodes": [],
            "pre_nodes": [],
            "post_nodes": [],
            "qualified": True,
            "minimum_ms": 0.0,
            "startup_ms": 0.0,
        }
    _begin_case(executor, case)
    ordered = topological_order(case)
    pre, timed, post = _joint_split(case, ordered)
    leaf = timed_leaf_for_rank(execution_plan, rank)
    control = runtime.control if isinstance(runtime, TorchJointRuntime) else None
    pre, timed, post = (
        [node for node in cut if not is_collective(node)
         or node_group_for_rank(execution_plan, str(node["node_id"]), rank) is not None]
        for cut in (pre, timed, post)
    )
    if isinstance(executor, OperatorExecutor):
        executor.execution_plan = execution_plan
        _prepare_nodes(executor, (*pre, *timed, *post))
    if control is not None:
        control.gather(case_ranks, "prepared")
    upstream = _data_upstream(case)
    has_collective = any(is_collective(node) for node in timed)
    run_kwargs: dict[str, Any] = {
        "kind": "collective" if has_collective else "operator",
        "nbytes": int(case.get("work_bytes") or max((int(node.get("nbytes") or 0) for node in timed), default=0)),
    }
    if world_size > 1:
        run_kwargs["world_size"] = len(leaf.member_ranks) if leaf else world_size
    if len(timed) > 1:
        run_kwargs["multi_op"] = True
    if blocker is not None:
        run_kwargs.update({"blocker": blocker, "blocker_receipt": blocker_receipt})
    groups = ctx.get("groups", getattr(runtime, "groups", {}))
    group_id = leaf.group_id if leaf and leaf.group_id else "world"
    case_group = _compiled_handle(groups, leaf.group_id) if leaf and leaf.group_id and world_size > 1 else None
    reducer = (_make_probe_reducer(runtime, executor, group=case_group, group_id=group_id)
               if case_group is not None else None)
    if leaf is not None and leaf.group_id is None and control is not None and len(leaf.member_ranks) > 1:
        def reducer(value: float) -> float:
            return max(control.gather(leaf.member_ranks, value))

    if reducer is not None:
        run_kwargs["probe_reduce"] = reducer
    rendezvous = (
        None
        if not has_collective or world_size <= 1 or case_group is None
        else _make_collective_rendezvous(runtime, executor, group=case_group, group_id=group_id)
    )
    if rendezvous is not None:
        run_kwargs["collective_rendezvous"] = rendezvous
        run_kwargs["collective_rendezvous_kind"] = COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
    _run_joint_cut(executor, pre, upstream, runtime)
    runtime.synchronize()
    if leaf is None:
        _run_joint_cut(executor, post, upstream, runtime)
        return {"status": "skipped_non_participant", "participating_ranks": case_ranks}
    node_ids, use_hot = [str(node.get("node_id")) for node in timed], isinstance(executor, OperatorExecutor)
    def launch_all() -> list[Any]:
        return [_launch(executor, node, _upstream(executor, str(node.get("node_id")), upstream)) for node in timed]

    def launch_static() -> list[Any]:
        return [_launch(executor, node, _upstream(executor, str(node.get("node_id")), upstream), hot=use_hot) for node in timed]

    eager = (
        _run_protocol(protocol, launch_all, case_id=f"{case.get('case_id')}.eager", run_kwargs=run_kwargs)
        if "eager" in modes
        else None
    )
    _check_host_fallback(eager, ctx)
    eager_q = (eager.get("qualified") is True) if isinstance(eager, Mapping) else True
    graph, capture_receipt, agreement, graph_ok = None, {"status": "skipped", "mode": "eager", "policy": DECODE_GRAPH_POLICY}, None, True
    if "aclgraph" in modes:
        graph, capture_receipt, agreement, graph_ok = _capture_and_time_graph(
            executor, runtime, protocol, case, timed, launch_static, run_kwargs,
            preserve_post_outputs=bool(post),
        )
        _check_host_fallback(graph, ctx)
    qualified = graph_ok if "aclgraph" in modes else eager_q
    unsupported = eager is None and capture_receipt.get("status") == "unsupported_binding"
    executed_post = [] if unsupported else _run_joint_cut(executor, post, upstream, runtime)
    primary = eager if eager is not None and (eager_q or not graph_ok or graph is None) else graph
    return _with_node_shapes(executor, timed, {
        "case_id": str(case.get("case_id")), "status": ("over_budget" if capture_receipt.get("over_budget")
                                                       else "unsupported_binding" if unsupported else "ok" if qualified else "unqualified"),
        "split": str(case.get("split") or "train"), "execution_modes": modes,
        "graph_policy": DECODE_GRAPH_POLICY, "timed_nodes": node_ids,
        "cut_nodes": [str(node.get("node_id")) for node in pre] + [str(node.get("node_id")) for node in post],
        "pre_nodes": [str(node.get("node_id")) for node in pre], "post_nodes": executed_post,
        "environment_mode": "separate_contexts", "eager": eager, "aclgraph": graph,
        "capture": capture_receipt, "outputs_agree": agreement, "qualified": qualified,
        **({"collective_rendezvous": primary["collective_rendezvous"]}
           if primary and primary.get("collective_rendezvous") else {}),
        **({"minimum_ms": primary["minimum_ms"], "startup_ms": 0.0}
           if primary is not None and "minimum_ms" in primary else {}),
        "validated": eager is not None or bool(agreement),
    })

__all__ = [
    "BOUNDARY_BYTES", "CANONICAL_ROUTE_GROUP_SIZES", "DECODE_GRAPH_POLICY", "DEFAULT_EXECUTION_MODES",
    "DEFAULT_OBSERVATION_BOUNDARY", "EXECUTION_MODES", "FLOAT32_NAME", "INTRA_NODE_HCCS_GROUP_SIZE",
    "INTRA_NODE_HCCS_ROUTE", "OperatorExecutor", "TorchJointRuntime", "_adjacency", "_cold_ring_capable",
    "_data_upstream", "_detach", "_dist_ready", "_emit_case_observations", "_empty_device_cache",
    "_is_oom_error", "_joint_split", "_launch", "_make_collective_rendezvous",
    "_normalized_modes", "_output_snapshot", "_run_pre", "_same_outputs", "_upstream", "execute_joint_case",
    "execute_local_case", "is_collective", "plan_timed_cut", "resolve_case_execution_modes",
    "split_timed", "timing_rows", "topological_order",
]
