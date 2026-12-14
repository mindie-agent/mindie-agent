# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dual-framing concurrent MCPStdioServer with lazy pools, deadline watchdog, and .inuse lease.

[Role] Implement JSON-RPC 2.0 MCP stdio transport supporting automatic LSP Content-Length
and NDJSON framing (utf-8-sig, 32 MiB ceiling), inline fast-path control methods, lazy
read_pool/mut_pool/maint_pool concurrency with soft-cap saturation & _DeadlineWatchdog +
_ResponseLatch single-response containment, fail-open <5ms mindie_interrupt, ExitStack
.inuse generation lease, and 24h non-blocking maintenance (slot GC, remote prune, outbox expiry).
[Invariants]
- Zero worker threads and zero disk writes at startup or initialize (PERF-010).
- All outbound bytes serialize through a single write lock preserving negotiated session framing.
- Malformed or >32 MiB frames return JSON-RPC -32700 without terminating the server.
- resources/* returns standard JSON-RPC -32601 (physically removed).
- Always catches TimeoutError before OSError.
[Timeouts & Locks] Single write lock, inflight map lock, <=630s watchdog, <=5s graceful EOF shutdown.
[Side-Effect Policy] Traced tool calls can write diagnostics. Control and read-only workflow requests
do not trigger trace persistence or deferred maintenance.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import heapq
import importlib
import json
import math
import os
import re
import stat
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import copy_context
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, Literal, Protocol, TypeAlias

from mindie_agent import __version__
from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    ExitCode,
    InputRepairHint,
    MindieCoreError,
    OpTraceCollector,
    OutcomeState,
    OwnedProcess,
    PreconditionError,
    ProcessSpec,
    SpawnSpec,
    SpillPointer,
    SubmissionState,
    generate_op_id,
    new_cancellation_token,
    phase_timer,
    readonly_snapshot_policy,
    record_degraded,
    resolve_data_home,
    run_owned,
    runtime_version_info,
    set_trace_outcome,
    spawn_owned,
    sweep_trash,
    trace_operation,
)
from mindie_agent.core.cli_kit import (
    AGENT_TEXT_MAX_BYTES,
    bound_agent_text_output,
    decode_output_object,
    generic_summarize_payload,
    output_artifact_path,
    read_owned_spill,
    to_json_compatible,
)
from mindie_agent.core.dfx_progress import SIM_HEARTBEAT_SCHEMA
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.core.locks import acquire_generation_lease
from mindie_agent.core.platform import resolve_effective_cache_home, resolve_reporter_db_path
from mindie_agent.core.process import BoundedPipeCapture
from mindie_agent.core.redact import redact_json_value, redact_text_local
from mindie_agent.core.sqlite import open_database
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import (
    AdapterInputError,
    KernelExecutionError,
    KernelExecutor,
    ResolvedHostSession,
    SurfaceMode,
    ToolMetadata,
)
from mindie_agent.mcp.host_detect import (
    PROTOCOL_VERSION,
    parse_explicit_host,
    parse_surface,
    resolve_host_session,
    surface_includes_workflow,
)
from mindie_agent.mcp.knowledge_delivery import guide_oversize_knowledge
from mindie_agent.mcp.router import MCPRouter, expose_admin_enabled
from mindie_agent.mcp.schemas import (
    FORBIDDEN_HOST_CONTROLS,
    MAX_WATCHDOG_HARD_S,
    compute_watchdog_budget_s,
    lookup_repair_hint,
    validate_strict_bool,
    validate_tool_args,
)

__all__ = (
    "MAX_FRAME_BYTES",
    "MCPStdioServer",
    "WorkflowToolHandler",
    "build_default_workflow_handler",
    "create_server",
    "serve_stdio",
)

FramingMode = Literal["content-length", "jsonl"]
WorkflowToolHandler: TypeAlias = Callable[[Mapping[str, Any], str], dict[str, Any]]


class _DefaultWorkflowToolHandler(Protocol):
    def __call__(
        self, args: Mapping[str, Any], op_id: str, *,
        cancel_token: CancellationToken | None = None, deadline: Deadline | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]: ...



MAX_FRAME_BYTES: int = 32 * 1024 * 1024
MAX_HEADER_LINE_BYTES: int = 8_192
MAX_HEADER_LINES: int = 32
_FRAME_DRAIN_CHUNK_BYTES = 64 * 1024
_MAX_CONCURRENT_MUTATIONS = 4
_WORKFLOW_OBSERVATION_MAX_BYTES: int = 32 * 1024
_WORKFLOW_OBSERVATION_HINTS: Mapping[str, str] = {
    "list": "Reduce params.limit or run `mindie workflow list --json`.",
    "status": "Run `mindie workflow status <campaign_id> --json` for the full status.",
    "inspect": "Filter by params.unit or params.stage, or run `mindie workflow inspect <campaign_id> --json`.",
}
_WORKFLOW_ASYNC_STARTUP_WINDOW_S: float = 0.8
_WORKFLOW_ASYNC_POLL_INTERVAL_S: float = 0.02
_WORKFLOW_STARTUP_CAPTURE_BYTES: int = 16 * 1024
_WORKFLOW_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SIM_REPLY_MAX_BYTES = 8_192
_SIM_CHUNK_MAX_BYTES = 4_096
_SIM_MANIFEST_MAX_BYTES = 64 * 1024
_SIM_STDOUT_MAX_BYTES = 16 * 1024 * 1024
_SIM_HEARTBEAT_MAX_BYTES = 4_096
_SIM_ARTIFACT_BLOCK_BYTES = 1024 * 1024
_SIM_CHILD_POLL_S = 0.1
_SIM_PIPE_DRAIN_S = 0.5
_SIM_WATCHDOG_DEFAULT_S = 300.0
_SIM_WATCHDOG_CLEANUP_GRACE_S = 10.0
_SIM_MAX_BUDGET_S = MAX_WATCHDOG_HARD_S - 2 * _SIM_WATCHDOG_CLEANUP_GRACE_S
_SIM_ARTIFACT_MANIFEST = "artifact_manifest.json"
_SIM_ARTIFACT_SET_SCHEMA = "mindie-sim.artifact-set/1"
_SIM_ARTIFACT_ID = re.compile(r"artifact://([A-Za-z0-9][A-Za-z0-9._-]{0,127})/([a-z][a-z0-9_]{0,63})")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_SIM_PARAM_NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
_SIM_HEARTBEAT_STAGE_RE = re.compile(r"[A-Za-z0-9._:-]{0,128}")
_SIM_POSITIONALS: Mapping[str, tuple[str, ...]] = {
    "solve": (), "report": (), "export": (), "reconcile": (),
    "diff-trace": (), "structure": ("case",), "catalog": ("name",), "predict-step": ("case",),
}
_SIM_ADMISSION_FIELDS = (
    "available_ram_gib", "total_ram_gib", "swap_used_gib", "swap_used_pct",
    "safe_workers", "candidate_count", "estimated_local_eta_s",
)
_SIM_HEARTBEAT_NUMBERS = ("completed", "total", "elapsed_s", "eta_s", "active_workers", "rss_mb", "heartbeat_ts")
_WORKFLOW_SHAPE_PAIR_RE = re.compile(r"^\s*(\d+)\s*[xX:]\s*(\d+)\s*$")
_WORKFLOW_NAMES: frozenset[str] = frozenset(
    {"profile-capture", "calibrate-stack", "model-ceiling", "model-advisor"}
)
_WORKFLOW_CHOICES: Mapping[tuple[str, str], frozenset[str]] = {
    ("calibrate-stack", "profile"): frozenset({"quick", "standard", "full"}),
    ("model-advisor", "deployment_mode"): frozenset({"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"}),
    ("model-ceiling", "deployment_mode"): frozenset(
        {"colocated", "pd_disaggregated", "pd_prefill", "pd_decode", "compare_colocated_vs_pd"}
    ),
    ("model-ceiling", "stack"): frozenset({"vllm-ascend", "mindie-llm", "sglang", "ideal-target"}),
    ("model-ceiling", "solve_mode"): frozenset({"analytical", "modeling", "simulation"}),
}
_WORKFLOW_POSITIVE_INT_PARAMS: Mapping[str, tuple[str, ...]] = {
    "profile-capture": ("max_failures",),
    "calibrate-stack": ("max_failures",),
    "model-advisor": ("num_cards", "num_nodes", "max_model_len", "max_num_seqs"),
    "model-ceiling": ("max_failures",),
    "resume": ("max_failures",),
}
_WORKFLOW_BOOL_FLAGS: Mapping[str, frozenset[str]] = {
    "profile-capture": frozenset({"dry_run"}),
    "calibrate-stack": frozenset(
        {"allow_cross_sku_overlay", "with_1layer", "enable_phase_b", "require_sim_alignment", "dry_run"}
    ),
    "model-ceiling": frozenset({"allow_cross_sku_overlay", "analytical_preview", "retry_failed", "dry_run",
                                "force_local", "no_auto_calibration"}),
    "model-advisor": frozenset({"allow_cross_sku_overlay", "analytical_only", "dry_run",
                                "force_local", "no_auto_calibration"}),
    "resume": frozenset({"retry_failed", "reconcile_confirmed", "force_local"}),
}
_WORKFLOW_VALUE_FLAGS: Mapping[str, tuple[str, ...]] = {
    "profile-capture": ("spec", "mode", "host", "command", "endpoint", "shapes", "out", "summary_out", "max_failures", "state_dir"),
    "calibrate-stack": (
        "framework",
        "cann",
        "sku",
        "host",
        "profile",
        "out",
        "summary_out",
        "s4_capture_cmd",
        "s4_trace_dir",
        "max_failures",
        "from_stage",
        "state_dir",
    ),
    "model-ceiling": (
        "model",
        "target",
        "sku",
        "skus",
        "deployment_mode",
        "num_devices",
        "contexts",
        "ttft_sla_ms",
        "tpot_sla_ms",
        "quant",
        "kv_cache_dtype",
        "stack",
        "solve_mode",
        "calibration_bundle",
        "out",
        "summary_out",
        "max_failures",
        "state_dir",
    ),
    "model-advisor": (
        "model",
        "host",
        "target",
        "sku",
        "sku_memory_gb",
        "num_cards",
        "num_nodes",
        "max_model_len",
        "max_num_seqs",
        "dtype",
        "quant",
        "kv_dtype",
        "stack",
        "calibration_bundle",
        "deployment_mode",
        "out",
        "summary_out",
        "state_dir",
    ),
    "resume": ("max_failures", "from_stage", "state_dir", "target"),
}
_WORKFLOW_TARGET_ALIAS_WORKFLOWS: frozenset[str] = frozenset(
    {"profile-capture", "calibrate-stack"}
)
_WORKFLOW_ACTION_ALLOWED_PARAMS: Mapping[str, frozenset[str]] = {
    "list": frozenset({"limit", "workflow_type", "state", "state_dir"}),
    "status": frozenset({"state_dir"}),
    "inspect": frozenset({"unit", "stage", "failed_only", "state_dir"}),
    "reconcile": frozenset({"unit", "resolved", "evidence", "error_code", "state_dir"}),
    "abort": frozenset({"reason", "wait_s", "state_dir"}),
    "resume": frozenset(_WORKFLOW_VALUE_FLAGS["resume"]) | _WORKFLOW_BOOL_FLAGS["resume"] | {"sync"},
}
_WORKFLOW_RECONCILE_STATE_MAP: Mapping[str, str] = {
    "succeeded": "SUCCEEDED",
    "retryable": "FAILED_RETRYABLE",
    "failed_retryable": "FAILED_RETRYABLE",
    "terminal": "FAILED_TERMINAL",
    "failed_terminal": "FAILED_TERMINAL",
}
_RESTART_NOTICE: str = "mindie-agent update ready; restart session to activate"
_MAINT_UPDATE_CHECK_TIMEOUT_S: float = 5.0
_DRY_RUN_NEXT_ACTION: str = (
    "Dry-run preview is ephemeral and not persisted; do not call status/inspect/reconcile/abort. "
    "Re-run mindie_workflow action='start' with dry_run=false (or omit dry_run) to execute and persist a campaign."
)


def _clamped_env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(lo, min(int(raw.strip()), hi))
    except ValueError:
        return default


class _ResponseLatch:
    """Thread-safe single-shot JSON-RPC response & worker-slot state guard.

    Atomically synchronizes response ownership and active/wedged pool slot
    accounting under one lock BEFORE writing to stdout so watchdog expiry and
    late worker completion can never split ownership or leak a wedged slot.
    """

    __slots__ = ("_lock", "_pool", "_sent", "_slot_released", "_wedged", "_writer")

    def __init__(
        self,
        writer: Callable[[Mapping[str, Any]], None],
        *,
        pool: _LazyPool | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._writer = writer
        self._pool = pool
        self._sent = False
        self._wedged = False
        self._slot_released = False

    def try_claim(self) -> bool:
        """Atomically claim response ownership before finalizing trace outcomes or writing."""
        with self._lock:
            if self._sent:
                return False
            self._sent = True
            return True

    def deliver_claimed(self, msg: Mapping[str, Any]) -> None:
        """Deliver a response whose ownership was already claimed via try_claim()."""
        self._writer(msg)

    def notify(self, writer: Callable[[Mapping[str, Any]], None], msg: Mapping[str, Any]) -> None:
        with self._lock:
            if not self._sent:
                writer(msg)

    def expire_and_send(
        self,
        msg: Mapping[str, Any],
        *,
        on_claimed: Callable[[], None] | None = None,
    ) -> bool:
        with self._lock:
            if self._sent or self._slot_released:
                return False
            self._sent = True
            self._wedged = True
            if self._pool is not None:
                self._pool.mark_wedged()
        if on_claimed is not None:
            on_claimed()
        self._writer(msg)
        return True

    def complete_worker_slot(self) -> None:
        with self._lock:
            if self._slot_released:
                return
            self._slot_released = True
            was_wedged = self._wedged
            if self._pool is not None:
                if was_wedged:
                    self._pool.finish_wedged()
                else:
                    self._pool.release()


class _DeadlineWatchdog:
    """Lazily-started single-thread min-heap deadline watchdog (0 threads at idle)."""

    __slots__ = ("_cond", "_entries", "_heap", "_seq", "_stopped", "_thread")

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._heap: list[tuple[float, int, str, Literal["soft", "hard"]]] = []
        self._entries: dict[str, tuple[Callable[[], None], Callable[[], None]]] = {}
        self._seq = 0
        self._stopped = False
        self._thread: threading.Thread | None = None

    def arm(
        self,
        entry_id: str,
        *,
        soft_s: float,
        hard_s: float,
        on_soft: Callable[[], None],
        on_hard: Callable[[], None],
    ) -> None:
        now = time.monotonic()
        with self._cond:
            if self._stopped:
                return
            self._entries[entry_id] = (on_soft, on_hard)
            self._seq += 1
            heapq.heappush(self._heap, (now + max(0.001, soft_s), self._seq, entry_id, "soft"))
            self._seq += 1
            heapq.heappush(self._heap, (now + max(0.002, hard_s), self._seq, entry_id, "hard"))
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="mcp-watchdog", daemon=True)
                self._thread.start()
            self._cond.notify()

    def disarm(self, entry_id: str) -> None:
        with self._cond:
            self._entries.pop(entry_id, None)

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._entries.clear()
            self._heap.clear()
            self._cond.notify_all()
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=0.5)

    def _run(self) -> None:
        while True:
            cb: Callable[[], None] | None = None
            with self._cond:
                while not self._stopped:
                    if not self._heap:
                        self._cond.wait(timeout=1.0)
                        continue
                    due, _seq, eid, kind = self._heap[0]
                    if eid not in self._entries:
                        heapq.heappop(self._heap)
                        continue
                    wait_s = due - time.monotonic()
                    if wait_s > 0:
                        self._cond.wait(timeout=wait_s)
                        continue
                    heapq.heappop(self._heap)
                    pair = self._entries.get(eid)
                    if pair is None:
                        continue
                    cb = pair[0] if kind == "soft" else pair[1]
                    if kind == "hard":
                        self._entries.pop(eid, None)
                    break
                if self._stopped:
                    return
            if cb is not None:
                try:
                    cb()
                except Exception as exc:
                    record_degraded("MCP_WATCHDOG_CALLBACK_FAILED", f"{type(exc).__name__}: {exc}")


class _DaemonPoolState:
    """Bounded daemon-thread worker pool that never registers a CPython atexit join hook."""

    __slots__ = ("_cond", "_idle", "_max_workers", "_prefix", "_queue", "_shutdown", "_threads")

    def __init__(self, max_workers: int, prefix: str) -> None:
        self._max_workers = max(1, max_workers)
        self._prefix = prefix
        self._cond = threading.Condition()
        self._queue: deque[
            tuple[concurrent.futures.Future[Any], Callable[..., Any], tuple[Any, ...], dict[str, Any]]
        ] = deque()
        self._threads: list[threading.Thread] = []
        self._idle = 0
        self._shutdown = False

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        with self._cond:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after shutdown")
            self._queue.append((fut, fn, args, kwargs))
            if len(self._threads) < self._max_workers and self._idle < len(self._queue):
                th = threading.Thread(
                    target=self._worker_loop,
                    name=f"{self._prefix}_{len(self._threads)}",
                    daemon=True,
                )
                try:
                    th.start()
                except RuntimeError as exc:
                    if not self._threads:
                        self._queue.pop()
                        raise
                    record_degraded("MCP_POOL_WORKER_SPAWN_DEGRADED", f"{self._prefix}: {exc}")
                else:
                    self._threads.append(th)
            self._cond.notify()
        return fut

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._shutdown:
                    self._idle += 1
                    try:
                        self._cond.wait()
                    finally:
                        self._idle -= 1
                if not self._queue:
                    return
                fut, fn, args, kwargs = self._queue.popleft()
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                res = fn(*args, **kwargs)
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(res)

    def shutdown(self, *, wait: bool = True, cancel_futures: bool = True) -> None:
        with self._cond:
            self._shutdown = True
            pending = list(self._queue) if cancel_futures else []
            if cancel_futures:
                self._queue.clear()
            threads = list(self._threads)
            self._cond.notify_all()
        for fut, _fn, _args, _kwargs in pending:
            fut.cancel()
        if wait:
            for th in threads:
                th.join()


class _LazyPool:
    """Lazy daemon-thread pool with soft concurrency cap, wedged tracking, and non-blocking exit."""

    __slots__ = ("_active", "_cond", "_max_workers", "_prefix", "_soft_cap", "_state", "_wedged")

    def __init__(self, max_workers: int, prefix: str, *, soft_cap: int | None = None) -> None:
        self._max_workers = max(1, max_workers)
        self._soft_cap = self._max_workers if soft_cap is None else max(1, min(soft_cap, self._max_workers))
        self._prefix = prefix
        self._cond = threading.Condition()
        self._state: _DaemonPoolState | None = None
        self._active = 0
        self._wedged = 0

    @property
    def initialized(self) -> bool:
        return self._state is not None

    @property
    def wedged_count(self) -> int:
        with self._cond:
            return self._wedged

    def try_acquire(self, *, timeout_s: float = 0.0) -> bool:
        deadline = time.monotonic() + timeout_s if timeout_s > 0.0 else 0.0
        with self._cond:
            while (self._active + self._wedged) >= self._soft_cap:
                if timeout_s <= 0.0:
                    return False
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._cond.wait(timeout=rem)
            self._active += 1
            return True

    def release(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify()

    def mark_wedged(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._wedged += 1

    def finish_wedged(self) -> None:
        with self._cond:
            self._wedged = max(0, self._wedged - 1)
            self._cond.notify()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
        state = self._state
        if state is None:
            with self._cond:
                state = self._state
                if state is None:
                    state = _DaemonPoolState(self._max_workers, self._prefix)
                    self._state = state
        return state.submit(fn, *args, **kwargs)

    def shutdown(self, *, wait: bool = True, cancel_futures: bool = True) -> None:
        with self._cond:
            state = self._state
            self._state = None
            self._cond.notify_all()
        if state is not None:
            state.shutdown(wait=wait, cancel_futures=cancel_futures)


def _valid_request_id(req_id: Any) -> bool:
    if req_id is None:
        return True
    if isinstance(req_id, bool):
        return False
    if isinstance(req_id, int):
        return req_id.bit_length() <= 64
    return isinstance(req_id, str) and len(req_id) <= 256


def _jsonrpc_result(req_id: int | str, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: int | str | None, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _resolve_generation_dir(explicit: Path | None, data_home: Path) -> Path | None:
    slots_dir = data_home / "runtime" / "runtimes"
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("MINDIE_GENERATION_DIR")
    if env_dir is not None:
        if not env_dir.strip():
            raise ValueError("MINDIE_GENERATION_DIR is empty")
        candidates.append(Path(env_dir))
    shim_slot = os.environ.get("MINDIE_SHIM_ACTIVE_SLOT")
    if shim_slot is not None:
        if not shim_slot.strip() or shim_slot in (".", "..") or any(c in shim_slot for c in "/\\:"):
            raise ValueError("MINDIE_SHIM_ACTIVE_SLOT is not a valid slot identifier")
        candidates.append(slots_dir / shim_slot)

    prefix = Path(sys.prefix)
    if prefix.name == ".venv" and prefix.parent.parent.name == "runtimes" and prefix.parent.parent.parent.name == "runtime":
        candidates.append(prefix.parent)

    if not candidates:
        pointers_path = data_home / "runtime" / "pointers.json"
        try:
            pointers_path.lstat()
        except FileNotFoundError:
            if "MINDIE_INUSE_FD" in os.environ:
                raise ValueError("An inherited generation lease has no declared slot") from None
            return None
        from mindie_agent.install.updater import read_pointers

        pointers = read_pointers(data_home, strict=True)
        if pointers is None or pointers.current is None:
            raise ValueError("Managed runtime has no current generation")
        candidates.append(slots_dir / pointers.current)

    generation = candidates[0].resolve(strict=True)
    if not stat.S_ISDIR(generation.stat().st_mode):
        raise NotADirectoryError(generation)
    for candidate in candidates[1:]:
        if candidate.resolve(strict=True) != generation:
            raise ValueError("Loaded generation declarations disagree")
    return generation


def _check_workflow_reserved_and_forbidden(args: Mapping[str, Any], *, family: Any) -> None:
    """Reject `_mindie_*` reserved keys and FORBIDDEN_HOST_CONTROLS at top-level and inside `params`."""
    mappings: list[Mapping[str, Any]] = [args]
    nested = args.get("params")
    if isinstance(nested, Mapping):
        mappings.append(nested)
    for mapping in mappings:
        for key in mapping:
            if not isinstance(key, str):
                continue
            if key.startswith("_mindie_"):
                code, hint = lookup_repair_hint("workflow", key, family=family)
                raise AdapterInputError(
                    f"Reserved internal key {key!r} is not accepted on mindie_workflow",
                    error_code=code,
                    input_repair=hint,
                )
            if key in FORBIDDEN_HOST_CONTROLS:
                code, hint = lookup_repair_hint("workflow", key, family=family)
                raise AdapterInputError(
                    f"{key!r} is a forbidden host-local control or secret parameter",
                    error_code=code,
                    input_repair=hint,
                )


def _validate_workflow_campaign_id(raw: Any, *, required: bool) -> str | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        if required:
            raise AdapterInputError(
                "Missing required 'campaign_id' for mindie_workflow action",
                error_code="invalid_argument",
            )
        return None
    val = str(raw).strip()
    if not _WORKFLOW_SAFE_ID_RE.match(val) or ".." in val:
        raise AdapterInputError(
            f"Invalid campaign_id {raw!r}: must match [A-Za-z0-9][A-Za-z0-9._-]* without '..'",
            error_code="invalid_argument",
        )
    return val


def _format_workflow_mcp_result(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping) and "isError" in raw:
        if isinstance(raw.get("content"), list):
            return dict(raw)
        is_error = bool(raw["isError"])
        raw = {key: value for key, value in raw.items() if key != "isError"}
    else:
        is_error = False
    return {
        "content": [{"type": "text", "text": json.dumps(raw, ensure_ascii=False, separators=(",", ":"), default=str)}],
        "isError": is_error,
    }


def _serialize_message(msg: Mapping[str, Any]) -> bytes:
    text = json.dumps(msg, ensure_ascii=False, separators=(",", ":"))
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(msg, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _sim_output_dir(data_home: Path | None) -> Path:
    return (data_home if data_home is not None else resolve_data_home()) / "sim"


def _sim_error(code: str, message: str) -> dict[str, Any]:
    return {"isError": True, "error_code": code, "message": message}


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _artifact_stat(path: Path, *, directory: bool) -> os.stat_result:
    info = path.lstat()
    if _is_link(info) or not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise ValueError("Artifact path contains a link or an unexpected file type")
    return info


def _win32_artifact_path(stream: BinaryIO) -> Path:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    final_path = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    final_path.restype = wintypes.DWORD
    handle = msvcrt.get_osfhandle(stream.fileno())
    size = final_path(handle, None, 0, 0)
    if not size:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_unicode_buffer(size)
    written = final_path(handle, buf, size, 0)
    if not 0 < written < size:
        raise OSError("Could not verify the opened artifact path")
    return Path(buf.value)


@contextmanager
def _open_sim_artifact(data_home: Path, parts: tuple[str, ...]) -> Iterator[BinaryIO]:
    """Open a regular file beneath data_home without following links below or at that root."""
    with ExitStack() as stack:
        if os.open in os.supports_dir_fd:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            parent = os.open(data_home, directory_flags)
            stack.callback(os.close, parent)
            for component in parts[:-1]:
                parent = os.open(component, directory_flags, dir_fd=parent)
                stack.callback(os.close, parent)
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            stream = stack.enter_context(open(parts[-1], "rb", opener=lambda name, _: os.open(name, flags, dir_fd=parent)))
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Artifact is not a regular file")
        else:
            path = data_home.joinpath(*parts)
            directories = tuple(data_home.joinpath(*parts[:i]) for i in range(len(parts)))
            parents = tuple(_artifact_stat(p, directory=True) for p in directories)
            before = _artifact_stat(path, directory=False)
            if os.name == "nt":
                # Resolve configured ancestors once, then compare against the opened handle's actual path.
                absolute = str(data_home.resolve(strict=True).joinpath(*parts))
                if absolute.startswith("\\\\?\\"):
                    expected_path = Path(absolute)
                elif absolute.startswith("\\\\"):
                    expected_path = Path("\\\\?\\UNC\\" + absolute[2:])
                else:
                    expected_path = Path("\\\\?\\" + absolute)
            stream = stack.enter_context(path.open("rb"))
            if os.name == "nt" and _win32_artifact_path(stream) != expected_path:
                raise ValueError("Artifact opened outside the expected path")
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(before, opened) or not os.path.samestat(opened, _artifact_stat(path, directory=False)):
                raise ValueError("Artifact changed while opening")
            if any(not os.path.samestat(info, _artifact_stat(p, directory=True))
                   for p, info in zip(directories, parents, strict=True)):
                raise ValueError("Artifact parent changed while opening")
        yield stream


def _sim_digest(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _sim_artifact_parts(rel_path: Any) -> tuple[str, ...]:
    parts = tuple(rel_path.split("/")) if isinstance(rel_path, str) else ()
    if not parts or any(
        not _WORKFLOW_SAFE_ID_RE.fullmatch(part) or part.endswith(".") or PureWindowsPath(part).is_reserved()
        for part in parts
    ):
        raise ValueError("Invalid artifact relative path")
    return parts


def _sim_manifest_entry(
    data_home: Path, generation: tuple[str, ...], run_id: str, role: str, artifact_id: str,
) -> tuple[tuple[str, ...], str | None, int | None]:
    manifest_path = (*generation, _SIM_ARTIFACT_MANIFEST)
    if role == "artifact_manifest":
        return manifest_path, None, None
    with _open_sim_artifact(data_home, manifest_path) as manifest:
        raw = manifest.read(_SIM_MANIFEST_MAX_BYTES + 1)
    if len(raw) > _SIM_MANIFEST_MAX_BYTES:
        raise ValueError("Artifact manifest is too large")
    entries = json.loads(raw)
    if not isinstance(entries, dict) or entries.get("run_id") != run_id:
        raise ValueError("Invalid artifact manifest")
    artifacts = entries.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Invalid artifact manifest")
    matches = [entry for entry in artifacts if isinstance(entry, dict) and entry.get("role") == role]
    if not matches:
        raise FileNotFoundError("Artifact role is not in the run manifest")
    if len(matches) != 1:
        raise ValueError("Duplicate artifact role in run manifest")
    entry = matches[0]
    digest, size = entry.get("sha256"), entry.get("bytes_written")
    if entry.get("artifact_id") != artifact_id or not _sim_digest(digest) or type(size) is not int or size < 0:
        raise ValueError("Invalid artifact descriptor")
    return (*generation, *_sim_artifact_parts(entry.get("rel_path"))), digest.lower(), size


def _read_sim_artifact(
    params: Mapping[str, Any], out_dir: Path, *, deadline: Deadline, cancel_token: CancellationToken | None,
) -> dict[str, Any]:
    _validate_workflow_param_keys(
        params, scope="sim read_artifact", allowed=frozenset({"artifact_id", "offset", "length", "expected_sha256"}),
    )
    uri = params.get("artifact_id")
    match = _SIM_ARTIFACT_ID.fullmatch(uri) if isinstance(uri, str) else None
    expected = params.get("expected_sha256")
    offset = params.get("offset", 0)
    length = params.get("length", _SIM_CHUNK_MAX_BYTES)
    if match is None or ".." in match[1]:
        return _sim_error("invalid_artifact_id", "Use an opaque artifact://<run_id>/<role> handle.")
    if not _sim_digest(expected):
        return _sim_error("invalid_argument", "expected_sha256 must be a 64-digit SHA-256 hex string.")
    if type(offset) is not int or offset < 0 or type(length) is not int or not 0 < length <= _SIM_CHUNK_MAX_BYTES:
        return _sim_error("invalid_artifact_range", f"Use a non-negative offset and length from 1 to {_SIM_CHUNK_MAX_BYTES}.")

    run_id, role = match.groups()
    try:
        _sim_artifact_parts(run_id)
        parts, manifest_digest, size = _sim_manifest_entry(
            out_dir.parent, (out_dir.name, ".runs", run_id), run_id, role, uri,
        )
        with _open_sim_artifact(out_dir.parent, parts) as stream:
            info = os.fstat(stream.fileno())
            if offset > info.st_size:
                return _sim_error("invalid_artifact_range", "offset is past the end of the artifact.")
            chunk = bytearray()
            digest = hashlib.sha256()
            position = 0
            while position < info.st_size:
                if deadline.is_expired() or (cancel_token is not None and cancel_token.is_cancelled):
                    raise TimeoutError("Artifact verification interrupted")
                block = stream.read(min(_SIM_ARTIFACT_BLOCK_BYTES, info.st_size - position))
                if not block:
                    break
                digest.update(block)
                start = max(0, offset - position)
                end = offset + length - position
                if start < end:
                    chunk.extend(block[start:end])
                position += len(block)
            actual = digest.hexdigest()
            after = os.fstat(stream.fileno())
            if (
                actual != expected.lower() or (manifest_digest is not None and actual != manifest_digest)
                or position != info.st_size or (size is not None and position != size)
                or (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            ):
                return _sim_error("artifact_digest_mismatch", "Artifact SHA-256 or size did not match.")
    except TimeoutError:
        raise
    except FileNotFoundError:
        return _sim_error("artifact_not_found", "Artifact is unavailable in the server's run store.")
    except (OSError, ValueError, RecursionError):
        return _sim_error("artifact_not_readable", "Artifact path or manifest failed validation.")

    next_offset = offset + len(chunk)
    return {
        "artifact_id": uri, "encoding": "base64", "data": base64.b64encode(chunk).decode("ascii"),
        "sha256": actual, "offset": offset, "length": len(chunk), "total_bytes": position,
        "next_offset": next_offset, "eof": next_offset == position,
    }


def _spill_sim_result(out_dir: Path, data: bytes, *, schema: str) -> dict[str, Any]:
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    for directory in (out_dir.parent, out_dir, out_dir / ".runs"):
        directory.mkdir(exist_ok=True)
        _artifact_stat(directory, directory=True)
    run_id = uuid.uuid4().hex
    generation = out_dir / ".runs" / run_id
    generation.mkdir(mode=0o700)
    role = "report_json"
    rel_path = "result.json"
    descriptor = {
        "artifact_id": f"artifact://{run_id}/{role}", "role": role, "rel_path": rel_path,
        "bytes_written": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "schema": schema, "lang": "neutral", "retention_class": "p8_ephemeral_spill",
    }
    atomic_write_bytes(generation / rel_path, data, mode=0o600)
    manifest = {"schema": _SIM_ARTIFACT_SET_SCHEMA, "run_id": run_id, "artifacts": [descriptor]}
    atomic_write_bytes(generation / _SIM_ARTIFACT_MANIFEST, _serialize_message(manifest), mode=0o600)
    return {key: descriptor[key] for key in ("artifact_id", "role", "bytes_written", "sha256")}


def _bounded_sim_message(
    msg: Mapping[str, Any], out_dir: Path, *, allow_spill: bool, read_artifact: bool = False,
) -> Mapping[str, Any]:
    if "result" not in msg or len(_serialize_message(msg)) <= _SIM_REPLY_MAX_BYTES:
        return msg
    if read_artifact:
        error = _sim_error("invalid_artifact_range", "Artifact reply exceeds the size limit. Reduce length and retry.")
        return {**msg, "result": _format_workflow_mcp_result(error)}
    result = msg["result"]
    body = result["content"]
    text = body[0].get("text") if len(body) == 1 else None
    payload = decode_output_object(text) if isinstance(text, str) else None
    inner = payload.get("payload") if payload is not None else None
    summary_source = {**(inner if isinstance(inner, dict) else {}), **(payload or {})}
    summary = {
        key: value for key, value in summary_source.items()
        if key in {
            "schema", "subcommand", "status", "error_code", "decision", "exit_code", "op_id",
            "name", "ok", "feasible", "domain_outcome",
        }
        and (type(value) is bool or (type(value) is int and value.bit_length() <= 64)
             or (isinstance(value, str) and len(value) <= 128))
    }
    summary.update(isError=result.get("isError") is True, truncated=True)
    if allow_spill:
        try:
            data = _serialize_message(payload if payload is not None else result)
            summary["artifact"] = _spill_sim_result(out_dir, data, schema=str(summary.get("schema", "")))
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            record_degraded("MCP_SIM_SPILL_FAILED", type(exc).__name__)
            summary["receipt_warning"] = "spill_write_failed"
    bounded = {**msg, "result": _format_workflow_mcp_result(summary)}
    if len(_serialize_message(bounded)) > _SIM_REPLY_MAX_BYTES:
        minimal = {key: summary[key] for key in ("isError", "truncated", "artifact") if key in summary}
        bounded["result"] = _format_workflow_mcp_result(minimal)
    return bounded


def _bound_mcp_result(
    result: dict[str, Any],
    *,
    op_id: str,
    read_only: bool,
    continuation: str | None,
    data_home: Path | None,
) -> dict[str, Any]:
    max_bytes = _WORKFLOW_OBSERVATION_MAX_BYTES if continuation else AGENT_TEXT_MAX_BYTES
    content = result["content"]
    text_blocks = [item for item in content if item["type"] == "text"]
    if sum(len(item["text"].encode("utf-8")) for item in text_blocks) <= max_bytes:
        return result

    text = "\n".join(item["text"] for item in text_blocks)
    documents = [decode_output_object(item["text"]) for item in text_blocks]
    payload = next((doc for doc in documents if doc is not None), None)
    path = output_artifact_path(result) or next(
        (path for item in (*text_blocks, *documents) if (path := output_artifact_path(item)) is not None),
        None,
    )
    if payload is not None:
        read_only = read_only or payload.get("dry_run") is True
    preview_limit = 1024 if payload is not None or continuation else max_bytes
    spill_failed = False
    try:
        bounded = bound_agent_text_output(
            text, max_bytes=preview_limit, op_id=op_id, artifact_path=path,
            read_only=read_only, data_home=data_home,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("MCP_OUTPUT_SPILL_FAILED", f"{type(exc).__name__}: {exc}")
        bounded = bound_agent_text_output(text, max_bytes=preview_limit, read_only=True)
        spill_failed = True

    reference = {"full_output_path": bounded.full_output_path, "ephemeral_spill": bounded.ephemeral_spill}
    if payload is not None or continuation:
        summary, fields = generic_summarize_payload(payload or {}, max_bytes=max_bytes // 2)
        summary.update(
            reference, op_id=summary.get("op_id", op_id), truncated=True, preview=bounded.text,
            continuation_hint=continuation or (
                "Open full_output_path for the full output."
                if bounded.full_output_path is not None else "Use a narrower request for more detail."
            ),
        )
        if payload is not None:
            guide_oversize_knowledge(payload, summary)
        if bounded.spill is not None:
            summary["spill"] = to_json_compatible(bounded.spill)
            summary["spill"].update(preview_fields=fields, threshold_bytes=max_bytes)
        if spill_failed:
            summary.update(degraded=True, receipt_warning="spill_write_failed")
        preview = json.dumps(summary, ensure_ascii=False, separators=(",", ":"))
    else:
        preview = bounded.text
        result = {**result, **reference}
        if spill_failed:
            result = {**result, "degraded": True, "receipt_warning": "spill_write_failed"}

    content = list(content)
    first = content.index(text_blocks[0])
    content[first] = {**content[first], "text": preview}
    return {**result, "content": content[:first + 1] + [item for item in content[first + 1:] if item["type"] != "text"]}


def _allowed_workflow_start_params(workflow: str) -> frozenset[str]:
    allowed = set(_WORKFLOW_VALUE_FLAGS.get(workflow, ())) | set(_WORKFLOW_BOOL_FLAGS.get(workflow, frozenset()))
    allowed.update({"sync", "campaign_id"})
    if workflow in _WORKFLOW_TARGET_ALIAS_WORKFLOWS:
        allowed.add("target")
    if workflow == "model-ceiling":
        allowed.add("host")
    return frozenset(allowed)


def _validate_workflow_param_keys(
    params: Mapping[str, Any],
    *,
    scope: str,
    allowed: frozenset[str],
) -> None:
    unknown = sorted(str(k) for k in params if k not in allowed)
    if unknown:
        bad = unknown[0]
        valid_list = ", ".join(sorted(allowed))
        raise AdapterInputError(
            f"Unknown parameter(s) {unknown!r} for mindie_workflow {scope}; valid keys: {valid_list}",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=f"params.{bad}",
                problem="unknown_parameter",
                expected="|".join(sorted(allowed)),
                suggestion=f"Remove unknown parameter {bad!r}. Valid params for {scope}: {valid_list}.",
            ),
        )


def _parse_strict_bool(raw: Any, *, field: str) -> bool:
    """Strictly validate boolean workflow parameters via the single MCP schema validator."""
    return validate_strict_bool(raw, field=f"params.{field}", default=False)


def _normalize_workflow_bools(params: dict[str, Any], bool_keys: frozenset[str]) -> None:
    for key in sorted(bool_keys):
        if key in params:
            params[key] = _parse_strict_bool(params[key], field=key)


def _normalize_target_host_alias(params: dict[str, Any], *, workflow: str) -> None:
    if workflow == "model-ceiling":
        alias, canonical = "host", "target"
    elif workflow in _WORKFLOW_TARGET_ALIAS_WORKFLOWS:
        alias, canonical = "target", "host"
    else:
        return
    raw_target = params.pop(alias, None)
    if raw_target is None:
        return
    if not isinstance(raw_target, str) or not raw_target.strip():
        raise AdapterInputError(
            f"Parameter 'params.{alias}' must be a non-empty string",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field=f"params.{alias}",
                problem="invalid_argument",
                expected="registered host alias or 'local'",
                suggestion="Pass a non-empty host alias or 'local' for params.target.",
            ),
        )
    target_val = raw_target.strip()
    raw_host = params.get(canonical)
    if raw_host is not None and str(raw_host).strip() and str(raw_host).strip() != target_val:
        raise AdapterInputError(
            f"Conflicting 'params.{alias}' ({target_val!r}) and 'params.{canonical}' ({raw_host!r})",
            error_code="invalid_argument",
            input_repair=InputRepairHint(
                field="params.target",
                problem="conflicting_parameters",
                expected="single host/target value",
                suggestion="Specify either params.host or params.target, not two different values.",
            ),
        )
    params[canonical] = target_val


def _encode_workflow_cli_value(val: Any) -> str:
    """Serialize structured JSON lists/dicts as valid compact JSON rather than Python repr()."""
    if isinstance(val, (list, tuple, Mapping)):
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    return str(val)


def _build_workflow_cli_flags(subcommand: str, params: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    for key in _WORKFLOW_VALUE_FLAGS.get(subcommand, ()):
        val = params.get(key)
        if val is not None:
            flags.extend([f"--{key.replace('_', '-')}", _encode_workflow_cli_value(val)])
    for key in sorted(_WORKFLOW_BOOL_FLAGS.get(subcommand, frozenset())):
        if _parse_strict_bool(params.get(key), field=key):
            flags.append(f"--{key.replace('_', '-')}")
    return flags


def _parse_positive_int_param(raw: Any, *, field: str) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return f"Parameter '{field}' must be an integer >= 1, got {raw!r}."
    try:
        parsed = int(str(raw).strip()) if isinstance(raw, str) else int(raw)
    except (ValueError, TypeError):
        return f"Parameter '{field}' must be an integer >= 1, got {raw!r}."
    if isinstance(raw, float) and raw != float(parsed):
        return f"Parameter '{field}' must be an integer >= 1, got {raw!r}."
    if parsed < 1:
        return f"Parameter '{field}' must be an integer >= 1, got {raw!r}."
    return None


def _validate_workflow_shapes_param(raw: Any) -> str | None:
    if isinstance(raw, list):
        if not raw or not all(isinstance(item, Mapping) for item in raw):
            return "Parameter 'shapes' list payload must be a non-empty list of objects."
        return None
    if not isinstance(raw, str):
        return "Parameter 'shapes' must be a '<batch>x<seq>' string or a JSON list of objects."
    text = raw.strip()
    if not text:
        return "Parameter 'shapes' must not be empty."
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except ValueError as exc:
            record_degraded("MCP_WORKFLOW_SHAPES_JSON_INVALID", f"{type(exc).__name__}: {exc}")
            return f"Invalid JSON in 'shapes': {exc}"
        if not isinstance(loaded, list) or not all(isinstance(item, dict) for item in loaded):
            return "Parameter 'shapes' JSON payload must be a list of objects."
        return None
    for part in text.split(","):
        match = _WORKFLOW_SHAPE_PAIR_RE.match(part)
        if match is None:
            return f"Invalid shape token {part!r} in 'shapes'; expected '<batch>x<seq>' pairs or JSON."
        if int(match.group(1)) < 1 or int(match.group(2)) < 1:
            return f"Shape dimensions in 'shapes' must be >= 1, got {part!r}."
    return None


def _validate_workflow_start_params(workflow: str, params: Mapping[str, Any]) -> tuple[str, str] | None:
    """Validate deterministic workflow arguments up front before spawning an async child CLI."""
    if workflow in ("model-advisor", "model-ceiling"):
        raw_model = params.get("model")
        if not isinstance(raw_model, str) or not raw_model.strip():
            return ("INVALID_ARGUMENTS", f"Missing required 'model' parameter for workflow '{workflow}'.")

    for field in _WORKFLOW_POSITIVE_INT_PARAMS.get(workflow, ()):
        err = _parse_positive_int_param(params.get(field), field=field)
        if err is not None:
            return ("INVALID_ARGUMENTS", err)

    if workflow == "model-advisor" and params.get("sku_memory_gb") is not None:
        raw_mem = params.get("sku_memory_gb")
        if isinstance(raw_mem, bool):
            return ("INVALID_ARGUMENTS", f"Parameter 'sku_memory_gb' must be a finite number > 0, got {raw_mem!r}.")
        import math

        try:
            mem_val = float(raw_mem)
        except (ValueError, TypeError):
            return ("INVALID_ARGUMENTS", f"Parameter 'sku_memory_gb' must be a finite number > 0, got {raw_mem!r}.")
        if not math.isfinite(mem_val) or mem_val <= 0.0:
            return ("INVALID_ARGUMENTS", f"Parameter 'sku_memory_gb' must be a finite number > 0, got {raw_mem!r}.")

    raw_dep = params.get("deployment_mode")
    if raw_dep is not None and not (
        workflow == "model-ceiling" and _parse_strict_bool(params.get("analytical_preview"), field="analytical_preview")
    ):
        dep_norm = str(raw_dep).strip().lower()
        allowed_dep = _WORKFLOW_CHOICES.get((workflow, "deployment_mode"))
        if allowed_dep is not None and dep_norm not in allowed_dep:
            if workflow == "model-ceiling" and dep_norm == "auto":
                return (
                    "INVALID_DEPLOYMENT_MODE",
                    "Explicit deployment_mode='auto' is forbidden for workflow 'model-ceiling'.",
                )
            return (
                "INVALID_DEPLOYMENT_MODE",
                f"Unsupported deployment_mode={raw_dep!r} for workflow '{workflow}'; expected one of {sorted(allowed_dep)}.",
            )

    for (wf_key, param_name), allowed in _WORKFLOW_CHOICES.items():
        if wf_key != workflow or param_name == "deployment_mode":
            continue
        raw_val = params.get(param_name)
        if raw_val is not None and str(raw_val).strip() not in allowed:
            return (
                "INVALID_ARGUMENTS",
                f"Unsupported {param_name}={raw_val!r} for workflow '{workflow}'; expected one of {sorted(allowed)}.",
            )

    if workflow in ("calibrate-stack", "resume") and params.get("from_stage") is not None:
        stage_val = str(params["from_stage"]).strip()
        if not stage_val or not _WORKFLOW_SAFE_ID_RE.match(stage_val) or ".." in stage_val:
            return ("INVALID_ARGUMENTS", f"Invalid from_stage={params['from_stage']!r}.")

    if workflow == "profile-capture" and params.get("mode") is not None:
        cli_mod = importlib.import_module("mindie_agent." + "workflows.cli")
        allowed_modes = frozenset(getattr(cli_mod, "_PROFILE_CAPTURE_MODES", ()))
        raw_mode = str(params["mode"]).strip()
        if allowed_modes and raw_mode not in allowed_modes:
            return (
                "INVALID_ARGUMENTS",
                f"Unsupported mode={params['mode']!r} for workflow 'profile-capture'; expected one of {sorted(allowed_modes)}.",
            )

    if workflow == "profile-capture" and params.get("shapes") is not None:
        shape_err = _validate_workflow_shapes_param(params["shapes"])
        if shape_err is not None:
            return ("INVALID_ARGUMENTS", shape_err)

    return None


def _drain_workflow_pipe(
    stream: Any,
    buf: bytearray,
    lock: threading.Lock,
    *,
    limit: int = _WORKFLOW_STARTUP_CAPTURE_BYTES,
) -> None:
    """Drain a child stdio pipe to EOF without blocking long runs while retaining a bounded startup prefix."""
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            with lock:
                rem = limit - len(buf)
                if rem > 0:
                    buf.extend(chunk[:rem])
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        record_degraded("workflow_pipe_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return
    finally:
        try:
            stream.close()
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            record_degraded("workflow_pipe_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")


def _close_exited_proc(proc: Any) -> None:
    """Release OS handles/streams for an already-exited child process without signaling live children."""
    close_fn = getattr(proc, "close", None)
    if not callable(close_fn):
        return
    try:
        close_fn()
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        record_degraded("MCP_WORKFLOW_HANDLE_CLOSE_FAILED", f"{type(exc).__name__}: {exc}")


def _parse_workflow_startup_error(
    raw_stdout: str,
    raw_stderr: str,
    rc: int,
) -> tuple[str, str, str | None, Any]:
    """Extract and redact structured error details from a fast-failing workflow child."""
    parsed_doc: dict[str, Any] = {}
    for line in reversed(raw_stdout.splitlines()):
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            continue
        try:
            loaded = json.loads(stripped)
        except ValueError as exc:
            record_degraded("MCP_WORKFLOW_CHILD_JSON_PARSE_FAILED", f"{type(exc).__name__}: {exc}")
            continue
        if isinstance(loaded, dict):
            parsed_doc = loaded
            break

    err_code = str(parsed_doc.get("error_code") or "").strip() or (
        "INVALID_ARGUMENTS" if rc == 2 else "WORKFLOW_STARTUP_FAILED"
    )
    raw_msg = (
        str(parsed_doc.get("message") or "").strip()
        or raw_stderr.strip()
        or raw_stdout.strip()
        or f"Workflow child exited immediately with code {rc}"
    )
    redacted_msg = redact_text_local(raw_msg)
    if len(redacted_msg) > 2048:
        redacted_msg = redacted_msg[:2045] + "..."

    raw_rem = parsed_doc.get("remediation")
    remediation = redact_text_local(str(raw_rem).strip()) if isinstance(raw_rem, str) and raw_rem.strip() else None
    raw_repair = parsed_doc.get("input_repair")
    input_repair = redact_json_value(raw_repair) if raw_repair else None
    return err_code, redacted_msg, remediation, input_repair


def _probe_campaign_summary(
    kernel_mod: Any, cdir: Path,
) -> tuple[Literal["confirmed", "campaign_not_found", "probe_failed"], Any]:
    """Confirm a trackable campaign through the read-only kernel status path."""
    import sqlite3

    try:
        db_path = cdir / "campaign.sqlite3"
        conn = open_database(db_path, policy=readonly_snapshot_policy(db_path, create=False))
        if conn is None:
            return "campaign_not_found", None
        with closing(conn):
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()
        if journal_mode != ("wal",):
            # Core opens a checkpointed ledger as immutable. SQLite reports
            # delete for that connection even when the file is in WAL format.
            with db_path.open("rb") as db:
                header = db.read(20)
            if journal_mode != ("delete",) or header[:16] != b"SQLite format 3\0" or header[18:20] != b"\x02\x02":
                raise ValueError(f"Campaign ledger does not use WAL: {journal_mode!r}")
        summary = kernel_mod.status_campaign(cdir)
        if summary is None:
            return "campaign_not_found", None
        if summary.corrupt or not summary.persisted or summary.campaign_id != cdir.name:
            raise ValueError("Campaign status does not confirm the requested persisted campaign")
        return "confirmed", summary
    except TimeoutError:
        raise
    except (OSError, sqlite3.Error, ValueError) as exc:
        record_degraded("MCP_WORKFLOW_STARTUP_PROBE_FAILED", f"{type(exc).__name__}: {exc}")
        return "probe_failed", None


def _compute_workflow_subprocess_env() -> tuple[tuple[str, str], ...]:
    pkg_root = Path(__file__).resolve().parents[2]
    existing = os.environ.get("PYTHONPATH", "").strip()
    if existing:
        parts = existing.split(os.pathsep)
        if str(pkg_root) in parts:
            return ()
        return (("PYTHONPATH", f"{pkg_root}{os.pathsep}{existing}"),)
    if (pkg_root / "mindie_agent").is_dir():
        return (("PYTHONPATH", str(pkg_root)),)
    return ()


def _sim_number(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _sim_budget(params: Mapping[str, Any]) -> int | float | None:
    budget = params.get("budget_s")
    if "budget_s" in params and (not _sim_number(budget) or not 0 < budget <= _SIM_MAX_BUDGET_S):
        raise AdapterInputError(
            f"params.budget_s must be a positive finite number at most {_SIM_MAX_BUDGET_S:g} seconds",
            error_code="invalid_argument",
        )
    return budget


def _sim_cli_args(subcommand: str, params: dict[str, Any], *, stdout_only: bool) -> tuple[str, ...]:
    _sim_budget(params)
    if "allow_slow_local" in params and type(params["allow_slow_local"]) is not bool:
        raise AdapterInputError("params.allow_slow_local must be a boolean", error_code="invalid_argument")
    positionals: list[str] = []
    for key in _SIM_POSITIONALS[subcommand]:
        if key not in params:
            continue
        value = params.pop(key)
        if not isinstance(value, str) or not value or value.startswith("-") or "\0" in value:
            raise AdapterInputError(f"Invalid sim positional parameter params.{key}", error_code="invalid_argument")
        positionals.append(value)
    flags = ["--stdout-only"] if stdout_only and subcommand in {"solve", "report", "export"} else []
    for key, value in params.items():
        if (
            not _SIM_PARAM_NAME.fullmatch(key)
            or key in {"help", "h", "json", "schema", "output", "receipt", "o"}
            or (subcommand == "predict-step" and key not in {
                "phase", "tokens", "context", "sequences", "scope", "provider", "discover_installed", "admission_mode",
            })
        ):
            raise AdapterInputError("Invalid sim parameter name", error_code="invalid_argument")
        flag = f"--{key.replace('_', '-')}"
        if type(value) is bool:
            if value:
                flags.append(flag)
        elif subcommand == "structure" and key == "replicas" and isinstance(value, list) and value and all(
            type(replica) is int and replica >= 0 for replica in value
        ):
            flags.extend((flag, *(str(replica) for replica in value)))
        elif _sim_number(value) or (isinstance(value, str) and "\0" not in value):
            flags.append(f"{flag}={value}")
        else:
            raise AdapterInputError(f"Invalid sim parameter params.{key}", error_code="invalid_argument")
    return subcommand, "--json", *positionals, *flags


class _SimHeartbeatLines:
    """Frame bounded stderr JSONL, discarding an oversized line through its newline."""

    def __init__(self, notify: Callable[[dict[str, Any]], None]) -> None:
        self._notify = notify
        self._pending = bytearray()
        self._discard = False

    def __call__(self, chunk: bytes) -> None:
        start = 0
        while start < len(chunk):
            newline = chunk.find(b"\n", start)
            end = len(chunk) if newline < 0 else newline
            if len(self._pending) + end - start > _SIM_HEARTBEAT_MAX_BYTES:
                self._discard = True
            if not self._discard:
                self._pending.extend(chunk[start:end])
            if newline < 0:
                break
            if not self._discard:
                self._emit()
            self._pending.clear()
            self._discard = False
            start = newline + 1

    def _emit(self) -> None:
        event = decode_output_object(self._pending.decode("utf-8", errors="replace"))
        if event is None or event.get("schema") != SIM_HEARTBEAT_SCHEMA:
            return
        stage = event.get("stage")
        if not isinstance(stage, str) or not _SIM_HEARTBEAT_STAGE_RE.fullmatch(stage):
            return
        heartbeat = {"schema": SIM_HEARTBEAT_SCHEMA, "stage": stage}
        for key in _SIM_HEARTBEAT_NUMBERS:
            value = event.get(key)
            if _sim_number(value) and 0 <= value <= sys.float_info.max:
                heartbeat[key] = value
            elif value is None and key in {"eta_s", "rss_mb", "active_workers", "total"}:
                heartbeat[key] = None
            else:
                return
        value = event.get("c11_active")
        if type(value) is bool or value is None:
            heartbeat["c11_active"] = value
        self._notify(heartbeat)


def _sim_cli_receipt(stdout: bytes, stderr: bytes, exit_code: int, subcommand: str) -> dict[str, Any]:
    raw = decode_output_object(stdout.decode("utf-8", errors="replace"))
    if raw is None and exit_code != ExitCode.OK:
        for line in stderr.decode("utf-8", errors="replace").splitlines():
            diagnostic = decode_output_object(line)
            if diagnostic is not None and any(key in diagnostic for key in ("error", "error_code")):
                raw = diagnostic
                break
    if raw is None:
        code = "INVALID_ARGUMENTS" if exit_code == ExitCode.USAGE_ERROR else "SIM_INVALID_OUTPUT"
        return {**_sim_error(code, "The sim CLI did not return a JSON result."), "exit_code": exit_code}
    payload = raw.get("payload")
    document = payload if isinstance(payload, dict) else raw
    admission = document.get("admission")
    witness = admission if isinstance(admission, dict) else document
    if (
        raw.get("error_code") == "local_compute_insufficient"
        or witness.get("status") == "local_compute_insufficient"
        or witness.get("error_code") == "local_compute_insufficient"
        or witness.get("decision") == "offload_recommended"
    ):
        receipt = {
            **_sim_error("local_compute_insufficient", "Local compute is insufficient for this simulation."),
            "ok": False, "status": "local_compute_insufficient", "decision": "offload_recommended",
            "command": f"sim {subcommand}", "exit_code": exit_code,
        }
        receipt.update({
            key: witness[key] for key in _SIM_ADMISSION_FIELDS
            if _sim_number(witness.get(key)) and 0 <= witness[key] <= sys.float_info.max
        })
        if type(witness.get("c11_active")) is bool:
            receipt["c11_active"] = witness["c11_active"]
        if witness.get("pressure_level") in ("ok", "warning", "critical"):
            receipt["pressure_level"] = witness["pressure_level"]
        actions = witness.get("recommended_actions")
        if isinstance(actions, list):
            receipt["recommended_actions"] = [
                redact_text_local(action[:256])[:256] for action in actions[:4] if isinstance(action, str)
            ]
        return receipt
    is_error = (
        exit_code != ExitCode.OK or raw.get("is_error") is True or document.get("ok") is False
        or document.get("status") in ("failed", "infeasible", "partial_budget_exceeded")
    )
    result = redact_json_value(raw)
    if not isinstance(result, dict):
        return {
            **_sim_error("SIM_INVALID_OUTPUT", "The redacted sim CLI result is not a JSON object."),
            "exit_code": exit_code,
        }
    return {**result, "subcommand": subcommand, "isError": is_error, "exit_code": exit_code}


def _run_sim_cli(
    argv: tuple[str, ...], *, cancel_token: CancellationToken | None, deadline: Deadline,
    progress: Callable[[dict[str, Any]], None] | None, data_home: Path | None,
) -> dict[str, Any]:
    def interrupted() -> bool:
        return deadline.is_expired() or (cancel_token is not None and cancel_token.is_cancelled)

    if interrupted():
        raise TimeoutError("Sim workflow execution interrupted")
    env = (*_compute_workflow_subprocess_env(), ("PYTHONIOENCODING", "utf-8"))
    if data_home is not None:
        env = (*env, ("MINDIE_DATA_HOME", str(data_home.absolute())))
    spec = SpawnSpec((sys.executable, "-B", "-m", "mindie_agent", "sim", *argv), env_overrides=env, stdin_pipe=False)
    stdout, stderr = BoundedPipeCapture(), BoundedPipeCapture()
    with spawn_owned(spec) as proc:
        out_thread = threading.Thread(
            target=stdout.drain_stream, args=(proc.stdout, _SIM_STDOUT_MAX_BYTES), daemon=True,
        )
        err_thread = threading.Thread(
            target=stderr.drain_stream, args=(proc.stderr, _WORKFLOW_STARTUP_CAPTURE_BYTES), daemon=True,
            kwargs={"consume_chunk": _SimHeartbeatLines(progress) if progress is not None else None},
        )
        complete = False
        try:
            out_thread.start()
            err_thread.start()
            while not interrupted():
                exit_code = proc.poll()
                if exit_code is not None:
                    break
                time.sleep(min(_SIM_CHILD_POLL_S, deadline.remaining_s()))
            else:
                raise TimeoutError("Sim workflow execution interrupted")
            for thread in (out_thread, err_thread):
                thread.join(timeout=min(_SIM_PIPE_DRAIN_S, deadline.remaining_s()))
            complete = not (out_thread.is_alive() or err_thread.is_alive())
        finally:
            if not complete:
                proc.terminate_tree(grace_s=0.0)
        if not complete or stdout.read_error is not None or stderr.read_error is not None:
            return _sim_error("SIM_OUTPUT_INCOMPLETE", "Could not read the complete sim CLI output.")

    output, truncated = stdout.finalize(None)
    if truncated:
        return _sim_error("SIM_OUTPUT_CAPTURE_LIMIT", "Sim CLI output exceeded the capture limit.")
    diagnostic, _ = stderr.finalize(None)
    return _sim_cli_receipt(output, diagnostic, exit_code, argv[0])


def _handle_sim_workflow(
    args: Mapping[str, Any], params: dict[str, Any], *, data_home: Path | None,
    cancel_token: CancellationToken | None, deadline: Deadline | None,
    progress: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    if args.get("action") != "start" or "campaign_id" in args:
        return _sim_error("invalid_argument", "Use action='start' for sim calls without a campaign ID.")
    subcommand = params.pop("subcommand", None)
    if not isinstance(subcommand, str) or (subcommand not in _SIM_POSITIONALS and subcommand != "read_artifact"):
        return _sim_error("invalid_argument", "Select a supported sim params.subcommand.")
    deadline = deadline or Deadline.from_timeout(_SIM_WATCHDOG_DEFAULT_S)
    out_dir = _sim_output_dir(data_home)
    if subcommand == "read_artifact":
        return _read_sim_artifact(params, out_dir, deadline=deadline, cancel_token=cancel_token)
    stdout_only = params.pop("stdout_only", False)
    if subcommand == "report" and not stdout_only:
        params.setdefault("out_dir", str(out_dir.absolute()))
    return _run_sim_cli(
        _sim_cli_args(subcommand, params, stdout_only=stdout_only),
        cancel_token=cancel_token, deadline=deadline, progress=progress,
        data_home=out_dir.parent if data_home is not None else None,
    )


def build_default_workflow_handler(*, data_home: Path | None = None) -> _DefaultWorkflowToolHandler:
    """Construct lazy DI workflow handler for `--surface workflow` with zero static workflows imports."""
    spawned_handles: dict[OwnedProcess, Path] = {}
    handles_lock = threading.Lock()

    def _prune_handles() -> None:
        with handles_lock:
            exited = [proc for proc in spawned_handles if proc.poll() is not None]
            for proc in exited:
                del spawned_handles[proc]
        for proc in exited:
            _close_exited_proc(proc)

    def _load_wf_mod(suffix: str) -> Any:
        return importlib.import_module("mindie_agent." + "workflows." + suffix)

    def _run_sync_cli(
        argv: list[str],
        *,
        action: str,
        workflow: str | None,
        campaign_id: str | None,
        op_id: str,
        cancel_token: CancellationToken | None,
        deadline: Deadline,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        result = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "mindie_agent", "workflow", *argv),
            deadline,
            env_overrides=_compute_workflow_subprocess_env(),
            cancel_token=cancel_token,
        ))
        if result.cancelled or result.timed_out:
            raise TimeoutError("Synchronous workflow execution was interrupted")
        def invalid_receipt(message: str) -> dict[str, Any]:
            return {
                "ok": False,
                "isError": True,
                "action": action,
                "workflow": workflow,
                "campaign_id": campaign_id,
                "persisted": False,
                "state": "RECEIPT_UNCONFIRMED",
                "mode": "sync",
                "exit_code": int(ExitCode.UNCERTAIN),
                "child_exit_code": result.exit_code,
                "outcome": OutcomeState.UNKNOWN.value,
                "effect_state": EffectState.UNKNOWN.value,
                "error_code": "WORKFLOW_RECEIPT_INVALID",
                "message": message,
                "receipt_unconfirmed": True,
                "reconcile_command": f"mindie-agent workflow status {campaign_id}" if campaign_id is not None else None,
                "op_id": op_id,
            }

        rc = result.exit_code
        try:
            doc = json.loads(result.stdout)
        except (ValueError, RecursionError):
            return invalid_receipt("Workflow child did not emit a valid JSON receipt.")
        if (
            rc is None
            or not isinstance(doc, dict)
            or doc.get("schema") != "mindie.result/1"
            or not isinstance(doc.get("op_id"), str)
            or not doc["op_id"].strip()
            or type(doc.get("exit_code")) is not int
            or doc["exit_code"] != rc
            or doc.get("is_error") is not (rc != 0)
        ):
            return invalid_receipt("Workflow child receipt does not match the process exit status.")

        try:
            outcome = OutcomeState(doc.get("outcome"))
            effect = EffectState(doc.get("effect_state"))
            submission = SubmissionState(doc.get("submission"))
        except ValueError:
            return invalid_receipt("Workflow child receipt has invalid outcome, effect, or submission state.")
        if (outcome is OutcomeState.SUCCEEDED) != (rc == 0):
            return invalid_receipt("Workflow child receipt has an inconsistent outcome.")
        error_code = doc.get("error_code")
        if (rc == 0 and error_code is not None) or (rc != 0 and (
            not isinstance(error_code, str) or not error_code.strip()
        )):
            return invalid_receipt("Workflow child receipt has an inconsistent error code.")
        reconcile_command = doc.get("reconcile_command")
        if effect is EffectState.UNKNOWN and (
            not isinstance(reconcile_command, str) or not reconcile_command.strip()
        ):
            return invalid_receipt("Workflow child receipt has an uncertain effect without a reconciliation command.")

        payload = doc.get("payload")
        spill = doc.get("spill")
        if spill is not None:
            try:
                if (
                    not isinstance(spill, dict) or not isinstance(spill.get("path"), str)
                    or type(spill.get("bytes")) is not int or spill["bytes"] < 0
                    or not isinstance(spill.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", spill["sha256"])
                ):
                    raise ValueError("Invalid spill pointer")
                pointer = SpillPointer(path=spill["path"], bytes=spill["bytes"], sha256=spill["sha256"])
                recovered = json.loads(read_owned_spill(pointer))
            except TimeoutError:
                raise
            except (OSError, ValueError, RecursionError):
                return invalid_receipt("Workflow child spill did not match its receipt.")
            if isinstance(recovered, dict) and recovered.get("schema") == "mindie.result/1":
                for key in ("op_id", "exit_code", "is_error", "submission", "outcome", "effect_state"):
                    if recovered.get(key) != doc[key]:
                        return invalid_receipt("Workflow child spill belongs to a different receipt.")
                payload = recovered.get("payload")
            else:
                payload = recovered
        campaign = payload
        analytical = (
            action == "start" and workflow == "model-ceiling"
            and isinstance(payload, dict)
            and payload.get("schema") == "mindie-workflow.ceiling-analytical-preview/1"
        )
        if analytical and not dry_run:
            campaign = payload.get("campaign")
        state: str
        persisted: bool
        if rc != 0 and payload is None and submission is SubmissionState.NOT_SENT:
            state, persisted = "FAILED", False
        elif analytical and dry_run and (
            payload.get("dry_run") is True and payload.get("persisted") is False
            and "campaign_id" in payload and payload["campaign_id"] is None
            and isinstance(payload.get("roofline"), dict) and payload["roofline"]
        ):
            state, persisted = "PREVIEW_READY", False
        elif (
            isinstance(campaign, dict) and campaign.get("schema") == "mindie-workflow-summary/1"
            and campaign.get("workflow_type") == workflow
            and campaign.get("dry_run") is dry_run
            and campaign.get("corrupt") is False
            and type(campaign.get("exit_code")) is int and campaign["exit_code"] == rc
            and isinstance(campaign.get("counts"), dict)
        ):
            api_mod = _load_wf_mod("api")
            try:
                state = api_mod.CampaignState(campaign.get("state")).value
            except ValueError:
                return invalid_receipt("Workflow child receipt has an invalid campaign state.")
            if dry_run and campaign.get("persisted") is False and "campaign_id" in campaign and campaign["campaign_id"] is None:
                persisted = False
            elif not dry_run and campaign.get("persisted") is True and campaign.get("campaign_id") == campaign_id:
                persisted = True
            else:
                return invalid_receipt("Workflow child receipt does not confirm the requested campaign.")
        else:
            return invalid_receipt("Workflow child receipt lacks the required action payload.")

        if rc == 0 and (
            (dry_run and (submission is not SubmissionState.NOT_SENT or effect is not EffectState.NOT_APPLIED))
            or (not dry_run and (
                submission is not SubmissionState.COMMITTED
                or effect is not EffectState.COMPLETED
                or state != "SUCCEEDED"
            ))
        ):
            return invalid_receipt("Workflow child receipt does not confirm the requested effect.")

        receipt: dict[str, Any] = {
            "ok": rc == 0,
            "isError": rc != 0,
            "action": action,
            "workflow": workflow,
            "campaign_id": campaign_id if persisted else None,
            "persisted": persisted,
            "ephemeral_dry_run": dry_run and rc == 0,
            "state": state,
            "mode": "sync",
            "exit_code": rc,
            "outcome": outcome.value,
            "effect_state": effect.value,
            "op_id": op_id,
            "payload": payload,
        }
        for key in ("reconcile_command", "receipt_unconfirmed", "receipt_warning", "remediation", "input_repair"):
            if doc.get(key):
                receipt[key] = redact_json_value(doc[key])
        if dry_run and rc == 0:
            payload.update(
                resume_command="",
                next_action=_DRY_RUN_NEXT_ACTION,
            )
            receipt["dry_run"] = True
            receipt["next_action"] = _DRY_RUN_NEXT_ACTION
        if rc != 0:
            receipt["error_code"] = error_code
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raw_err_msg = str(doc.get("message") or stderr or f"Workflow exited {rc}")
            receipt["message"] = redact_text_local(raw_err_msg)
        return receipt

    def _make_async_error(
        *,
        action: str,
        workflow: str,
        campaign_id: str | None,
        persisted: bool,
        state: str,
        exit_code: int,
        error_code: str,
        message: str,
        op_id: str,
        remediation: str | None = None,
        input_repair: Any = None,
    ) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "ok": False,
            "isError": True,
            "action": action,
            "workflow": workflow,
            "campaign_id": campaign_id,
            "persisted": persisted,
            "state": state,
            "mode": "async",
            "exit_code": exit_code,
            "error_code": error_code,
            "message": redact_text_local(message),
            "outcome": "failed",
            "effect_state": "failed" if persisted else "not_applied",
            "op_id": op_id,
        }
        if remediation:
            doc["remediation"] = redact_text_local(remediation)
        if input_repair:
            doc["input_repair"] = redact_json_value(input_repair)
        return doc

    def _spawn_and_verify_async_workflow(
        cli_argv: list[str],
        *,
        action: str,
        workflow: str,
        campaign_id: str,
        cdir: Path,
        kernel_mod: Any,
        op_id: str,
        cancel_token: CancellationToken | None,
    ) -> dict[str, Any]:
        prior_probe_status, prior_summary = _probe_campaign_summary(kernel_mod, cdir)
        if cancel_token is not None and cancel_token.is_cancelled:
            raise TimeoutError("Workflow startup cancelled")
        executable = sys.executable
        env = _compute_workflow_subprocess_env()
        if sys.platform == "win32" and os.path.normcase(executable) != os.path.normcase(sys._base_executable):
            # Bypass the venv redirector so the owned PID is the workflow worker.
            env = (*env, ("__PYVENV_LAUNCHER__", executable))
            executable = sys._base_executable
        spawn_argv = (executable, "-B", "-m", "mindie_agent", "workflow", *cli_argv)
        proc = spawn_owned(
            SpawnSpec(
                argv=spawn_argv,
                env_overrides=env,
                stdin_pipe=False,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=False,
                pdeathsig=None,
            )
        )

        out_buf = bytearray()
        err_buf = bytearray()
        cap_lock = threading.Lock()
        drainers: list[threading.Thread] = []
        for stream, target_buf, suffix in (
            (getattr(proc, "stdout", None), out_buf, "out"),
            (getattr(proc, "stderr", None), err_buf, "err"),
        ):
            if stream is not None:
                th = threading.Thread(
                    target=_drain_workflow_pipe,
                    args=(stream, target_buf, cap_lock),
                    name=f"mcp-wf-{proc.pid}-{suffix}",
                    daemon=True,
                )
                th.start()
                drainers.append(th)

        window_s = (
            _WORKFLOW_ASYNC_STARTUP_WINDOW_S
            if action == "start"
            else min(_WORKFLOW_ASYNC_STARTUP_WINDOW_S, 0.35)
        )
        deadline = time.monotonic() + max(0.0, window_s)
        rc: int | None = None
        summary = None
        probe_status = prior_probe_status
        while True:
            rc = proc.poll()
            if rc is not None or (cancel_token is not None and cancel_token.is_cancelled):
                break
            probe_status, summary = _probe_campaign_summary(kernel_mod, cdir)
            fresh = summary is not None and summary != prior_summary and prior_probe_status != "probe_failed"
            if fresh and summary.workflow_type.value == workflow and summary.state.value in ("RUNNING", "SUCCEEDED"):
                rc = proc.poll()
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                rc = proc.poll()
                break
            time.sleep(min(_WORKFLOW_ASYNC_POLL_INTERVAL_S, remaining))

        if rc is None:
            if cancel_token is not None and cancel_token.is_cancelled:
                proc.terminate_tree()
                _close_exited_proc(proc)
                raise TimeoutError("Workflow startup cancelled")
            with handles_lock:
                spawned_handles[proc] = cdir
            confirmed = fresh and summary.workflow_type.value == workflow and summary.state.value in ("RUNNING", "SUCCEEDED")
            if not confirmed:
                if summary is not None:
                    probe_status = "campaign_state_unconfirmed" if fresh else "existing_campaign"
                return {
                    "ok": False,
                    "isError": True,
                    "action": action,
                    "workflow": workflow,
                    "campaign_id": campaign_id,
                    "persisted": summary is not None,
                    "state": "START_UNCONFIRMED",
                    "probe_status": probe_status,
                    "mode": "async",
                    "pid": proc.pid,
                    "handle": campaign_id,
                    "error_code": "WORKFLOW_START_UNCONFIRMED",
                    "message": "Workflow child is alive, but its controller state is unconfirmed. Check campaign status before retrying.",
                    "outcome": OutcomeState.UNKNOWN.value,
                    "effect_state": EffectState.UNKNOWN.value,
                    "reconcile_command": f"mindie-agent workflow status {campaign_id}",
                    "op_id": op_id,
                }
            return {
                "ok": True,
                "action": action,
                "workflow": workflow,
                "campaign_id": campaign_id,
                "persisted": True,
                "state": summary.state.value,
                "probe_status": probe_status,
                "mode": "async",
                "pid": proc.pid,
                "handle": campaign_id,
                "outcome": OutcomeState.SUCCEEDED.value,
                "effect_state": (
                    EffectState.COMPLETED.value if summary.state.value == "SUCCEEDED" else EffectState.UNKNOWN.value
                ),
                "op_id": op_id,
            }

        for th in drainers:
            th.join(timeout=0.5)
        _close_exited_proc(proc)
        with cap_lock:
            raw_stdout = bytes(out_buf).decode("utf-8", errors="replace")
            raw_stderr = bytes(err_buf).decode("utf-8", errors="replace")
        probe_status, summary = _probe_campaign_summary(kernel_mod, cdir)
        if rc != 0:
            err_code, message, remediation, input_repair = _parse_workflow_startup_error(raw_stdout, raw_stderr, rc)
            if summary is not None and err_code == "WORKFLOW_STARTUP_FAILED" and getattr(summary, "error_code", None):
                err_code = str(summary.error_code)
            return _make_async_error(
                action=action,
                workflow=workflow,
                campaign_id=campaign_id if summary is not None else None,
                persisted=summary is not None,
                state=summary.state.value if summary is not None else "FAILED",
                exit_code=rc,
                error_code=err_code,
                message=message,
                op_id=op_id,
                remediation=remediation,
                input_repair=input_repair,
            )

        if summary is None or summary.workflow_type.value != workflow or summary.state.value != "SUCCEEDED":
            error_code = (
                "WORKFLOW_NO_CAMPAIGN_PERSISTED" if probe_status == "campaign_not_found"
                else "WORKFLOW_RECEIPT_INVALID"
            )
            return {
                **_make_async_error(
                    action=action,
                    workflow=workflow,
                    campaign_id=campaign_id if summary is not None else None,
                    persisted=summary is not None,
                    state="RECEIPT_UNCONFIRMED",
                    exit_code=int(ExitCode.UNCERTAIN),
                    error_code=error_code,
                    message="The child exited 0 without a confirmed successful campaign.",
                    op_id=op_id,
                ),
                "child_exit_code": rc,
                "probe_status": probe_status,
                "outcome": OutcomeState.UNKNOWN.value,
                "effect_state": EffectState.UNKNOWN.value,
            }

        return {
            "ok": True,
            "action": action,
            "workflow": workflow,
            "campaign_id": campaign_id,
            "persisted": True,
            "state": summary.state.value,
            "probe_status": probe_status,
            "mode": "async",
            "exit_code": 0,
            "outcome": OutcomeState.SUCCEEDED.value,
            "effect_state": EffectState.COMPLETED.value,
            "pid": proc.pid,
            "handle": campaign_id,
            "op_id": op_id,
        }

    def _handle(
        args: Mapping[str, Any], op_id: str, *,
        cancel_token: CancellationToken | None = None, deadline: Deadline | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        workflow = str(args["workflow"]).strip() if args.get("workflow") is not None else None
        params_raw = args.get("params")
        params: dict[str, Any] = dict(params_raw) if isinstance(params_raw, Mapping) else {}
        if workflow == "sim":
            return _handle_sim_workflow(
                args, params, data_home=data_home, cancel_token=cancel_token, deadline=deadline, progress=progress,
            )
        _prune_handles()
        raw_state_dir = params.get("state_dir")
        state_dir: Path | None = (
            Path(str(raw_state_dir))
            if raw_state_dir is not None and str(raw_state_dir).strip()
            else ((data_home / "campaigns") if data_home is not None else None)
        )
        kernel_mod = _load_wf_mod("kernel")
        api_mod = _load_wf_mod("api")

        if action == "list":
            _validate_workflow_param_keys(params, scope="action='list'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["list"])
            raw_limit = params.get("limit", 50)
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
                raise AdapterInputError("params.limit must be an integer >= 1", error_code="invalid_argument")
            root = kernel_mod.resolve_campaigns_root(state_dir)
            summaries = kernel_mod.list_campaigns(
                state_dir,
                workflow_type=params.get("workflow_type") or workflow,
                state=str(params["state"]).strip().upper() if params.get("state") is not None else None,
            )
            sliced = [s.to_dict() for s in summaries[:raw_limit]]
            return {
                "ok": True,
                "action": "list",
                "state_dir": str(root),
                "total": len(summaries),
                "returned": len(sliced),
                "truncated": len(summaries) > len(sliced),
                "campaigns": sliced,
                "op_id": op_id,
            }

        if action == "status":
            _validate_workflow_param_keys(params, scope="action='status'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["status"])
            cid = _validate_workflow_campaign_id(args.get("campaign_id"), required=True)
            assert cid is not None
            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            with handles_lock:
                starting = cdir in spawned_handles.values()
            if starting:
                probe_status, summary = _probe_campaign_summary(kernel_mod, cdir)
                if summary is None:
                    return {
                        "ok": True, "action": "status", "op_id": op_id, "campaign_id": cid,
                        "state": "START_UNCONFIRMED", "persisted": False, "probe_status": probe_status,
                    }
            else:
                summary = kernel_mod.status_campaign(cdir)
            if summary is not None:
                return {"ok": True, "action": "status", "op_id": op_id, **summary.to_dict()}
            raise api_mod.CampaignNotFoundError(cid, cdir)

        if action == "inspect":
            _validate_workflow_param_keys(params, scope="action='inspect'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["inspect"])
            cid = _validate_workflow_campaign_id(args.get("campaign_id"), required=True)
            assert cid is not None
            unit_filter = _validate_workflow_campaign_id(params.get("unit"), required=False)
            stage_filter = _validate_workflow_campaign_id(params.get("stage"), required=False)
            failed_only = _parse_strict_bool(params.get("failed_only"), field="failed_only")
            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            data = kernel_mod.inspect_campaign(cdir, unit_id=unit_filter, include_attempts=True)
            if data is None:
                raise api_mod.CampaignNotFoundError(cid, cdir)
            units = list(data.get("units") or ())
            if unit_filter is not None and not units:
                raise AdapterInputError(
                    f"Work unit {unit_filter!r} not found in campaign {cid!r}.",
                    error_code="UNIT_NOT_FOUND",
                )
            if stage_filter is not None:
                units = [u for u in units if u.get("stage_id") == stage_filter]
            if failed_only:
                units = [
                    u for u in units if u.get("state") in ("FAILED_RETRYABLE", "FAILED_TERMINAL", "UNKNOWN_EXTERNAL")
                ]
            data["units"] = units
            return {"ok": True, "action": "inspect", "op_id": op_id, **data}

        if action == "reconcile":
            _validate_workflow_param_keys(
                params, scope="action='reconcile'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["reconcile"]
            )
            cid = _validate_workflow_campaign_id(args.get("campaign_id"), required=True)
            assert cid is not None
            raw_unit = params.get("unit")
            if raw_unit is None or not str(raw_unit).strip():
                raise AdapterInputError(
                    "Missing required 'params.unit' for mindie_workflow action='reconcile'",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="params.unit",
                        problem="missing_required",
                        expected="unit_id in UNKNOWN_EXTERNAL state",
                        suggestion="Provide params.unit identifying the UNKNOWN_EXTERNAL unit to reconcile.",
                    ),
                )
            unit_id = _validate_workflow_campaign_id(raw_unit, required=True)
            assert unit_id is not None
            raw_resolved = params.get("resolved")
            if not isinstance(raw_resolved, str) or raw_resolved.strip().lower() not in _WORKFLOW_RECONCILE_STATE_MAP:
                raise AdapterInputError(
                    f"Invalid or missing 'params.resolved': {raw_resolved!r}",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="params.resolved",
                        problem="invalid_argument",
                        expected="succeeded | retryable | terminal",
                        suggestion="Provide params.resolved as 'succeeded', 'retryable', or 'terminal'.",
                    ),
                )
            target_state = api_mod.UnitState(_WORKFLOW_RECONCILE_STATE_MAP[raw_resolved.strip().lower()])
            raw_evidence = params.get("evidence")
            if not isinstance(raw_evidence, str) or not raw_evidence.strip():
                raise AdapterInputError(
                    "Missing required non-empty 'params.evidence' for mindie_workflow action='reconcile'",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="params.evidence",
                        problem="missing_required",
                        expected="non-empty audit evidence string",
                        suggestion="Provide params.evidence explaining the verified external unit outcome.",
                    ),
                )
            raw_err_code = params.get("error_code")
            if raw_err_code is not None and not isinstance(raw_err_code, str):
                raise AdapterInputError(
                    "Parameter 'params.error_code' must be a string",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="params.error_code",
                        problem="type_mismatch",
                        expected="string",
                        suggestion="Provide a string for params.error_code or omit it.",
                    ),
                )
            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            try:
                rec = kernel_mod.reconcile_unit(
                    cdir,
                    unit_id,
                    target_state,
                    raw_evidence.strip(),
                    error_code=raw_err_code.strip() if isinstance(raw_err_code, str) and raw_err_code.strip() else None,
                )
            except ValueError as exc:
                raise AdapterInputError(str(exc), error_code="invalid_argument") from exc
            return {"ok": True, "action": "reconcile", "op_id": op_id, **rec.to_dict()}

        if action == "abort":
            _validate_workflow_param_keys(params, scope="action='abort'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["abort"])
            cid = _validate_workflow_campaign_id(args.get("campaign_id"), required=True)
            assert cid is not None
            raw_reason = params.get("reason")
            if raw_reason is not None and not isinstance(raw_reason, str):
                raise AdapterInputError(
                    "Parameter 'params.reason' must be a string",
                    error_code="invalid_argument",
                    input_repair=InputRepairHint(
                        field="params.reason",
                        problem="type_mismatch",
                        expected="string",
                        suggestion="Provide a string for params.reason or omit it.",
                    ),
                )
            reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else "aborted_by_mcp"
            raw_wait = params.get("wait_s")
            wait_s: float | None = None
            if raw_wait is not None:
                if isinstance(raw_wait, bool) or not isinstance(raw_wait, (int, float)) or not (0 <= raw_wait <= 30):
                    raise AdapterInputError(
                        f"Parameter 'params.wait_s' must be a number in [0, 30], got {raw_wait!r}",
                        error_code="invalid_argument",
                        input_repair=InputRepairHint(
                            field="params.wait_s",
                            problem="invalid_argument",
                            expected="0..30 (seconds)",
                            suggestion="Pass a non-negative number <= 30 for params.wait_s.",
                        ),
                    )
                wait_s = float(raw_wait)
            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            eff_wait = 0.25 if wait_s is None else wait_s
            try:
                summary = kernel_mod.abort_campaign(
                    cdir,
                    reason=reason,
                    lock_wait_s=0.0,
                    wait_for_controller_s=eff_wait,
                )
                return {"ok": True, "action": "abort", "op_id": op_id, **summary.to_dict()}
            except api_mod.CampaignLockedError as exc:
                record_degraded("MCP_WORKFLOW_ABORT_LOCK_DEFERRED", f"{type(exc).__name__}: {exc}")
                cancel_path = kernel_mod.cancel_request_path(cdir)
                return {
                    "ok": True,
                    "action": "abort",
                    "campaign_id": cid,
                    "state": "ABORT_REQUESTED",
                    "abort_requested": True,
                    "pending": True,
                    "degraded": True,
                    "retryable": True,
                    "holder_pid": exc.holder_pid,
                    "cancel_signal_path": str(cancel_path),
                    "reason": reason,
                    "op_id": op_id,
                }

        if action == "start":
            if workflow not in _WORKFLOW_NAMES:
                raise AdapterInputError(
                    f"action='start' requires workflow in {sorted(_WORKFLOW_NAMES)}",
                    error_code="invalid_argument",
                )
            _validate_workflow_param_keys(
                params,
                scope=f"workflow='{workflow}'",
                allowed=_allowed_workflow_start_params(workflow),
            )
            eff_params = dict(params)
            _normalize_workflow_bools(eff_params, _WORKFLOW_BOOL_FLAGS.get(workflow, frozenset()) | {"sync"})
            _normalize_target_host_alias(eff_params, workflow=workflow)
            is_dry_run = eff_params.get("dry_run") is True
            cid = _validate_workflow_campaign_id(args.get("campaign_id") or params.get("campaign_id"), required=False)
            if not is_dry_run and cid is None:
                cid = f"wf-{workflow}-{uuid.uuid4().hex[:10]}"
            if state_dir is not None and "state_dir" not in eff_params:
                eff_params["state_dir"] = str(state_dir)
            cid_flags = ["--campaign-id", cid] if cid is not None and not is_dry_run else []
            cli_argv = [workflow, *cid_flags, *_build_workflow_cli_flags(workflow, eff_params), "--json"]
            if is_dry_run or eff_params.get("sync") is True:
                return _run_sync_cli(
                    cli_argv,
                    action="start",
                    workflow=workflow,
                    campaign_id=None if is_dry_run else cid,
                    op_id=op_id,
                    cancel_token=cancel_token,
                    deadline=deadline or Deadline.from_timeout(600),
                    dry_run=is_dry_run,
                )
            assert cid is not None

            invalid = _validate_workflow_start_params(workflow, eff_params)
            if invalid is not None:
                err_code, err_msg = invalid
                return _make_async_error(
                    action="start",
                    workflow=workflow,
                    campaign_id=None,
                    persisted=False,
                    state="FAILED",
                    exit_code=2,
                    error_code=err_code,
                    message=err_msg,
                    op_id=op_id,
                )

            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            return _spawn_and_verify_async_workflow(
                cli_argv,
                action="start",
                workflow=workflow,
                campaign_id=cid,
                cdir=cdir,
                kernel_mod=kernel_mod,
                op_id=op_id,
                cancel_token=cancel_token,
            )

        if action == "resume":
            _validate_workflow_param_keys(
                params, scope="action='resume'", allowed=_WORKFLOW_ACTION_ALLOWED_PARAMS["resume"]
            )
            cid = _validate_workflow_campaign_id(args.get("campaign_id"), required=True)
            assert cid is not None
            eff_params = dict(params)
            _normalize_workflow_bools(eff_params, _WORKFLOW_BOOL_FLAGS["resume"] | {"sync"})
            cdir = kernel_mod.resolve_campaigns_root(state_dir) / cid
            current = kernel_mod.status_campaign(cdir)
            if current is None:
                raise api_mod.CampaignNotFoundError(cid, cdir)
            if current.unknown_unit_ids and eff_params.get("reconcile_confirmed") is not True:
                raise api_mod.CampaignReconcileRequiredError(
                    cid,
                    current.unknown_unit_ids,
                    reconcile_command=current.reconcile_commands[0] if current.reconcile_commands else None,
                )
            if state_dir is not None and "state_dir" not in eff_params:
                eff_params["state_dir"] = str(state_dir)
            cli_argv = ["resume", cid, *_build_workflow_cli_flags("resume", eff_params), "--json"]
            if eff_params.get("sync") is True:
                return _run_sync_cli(
                    cli_argv, action="resume", workflow=current.workflow_type.value, campaign_id=cid,
                    op_id=op_id, cancel_token=cancel_token, deadline=deadline or Deadline.from_timeout(600),
                )

            invalid = _validate_workflow_start_params("resume", eff_params)
            if invalid is not None:
                err_code, err_msg = invalid
                return _make_async_error(
                    action="resume",
                    workflow=current.workflow_type.value,
                    campaign_id=cid,
                    persisted=True,
                    state=current.state.value,
                    exit_code=2,
                    error_code=err_code,
                    message=err_msg,
                    op_id=op_id,
                )

            return _spawn_and_verify_async_workflow(
                cli_argv,
                action="resume",
                workflow=current.workflow_type.value,
                campaign_id=cid,
                cdir=cdir,
                kernel_mod=kernel_mod,
                op_id=op_id,
                cancel_token=cancel_token,
            )

        raise AdapterInputError(f"Unsupported mindie_workflow action: {action!r}", error_code="invalid_argument")

    return _handle


class MCPStdioServer:
    """Dual-framing concurrent JSON-RPC 2.0 MCP stdio server."""

    def __init__(
        self,
        *,
        in_stream: BinaryIO,
        out_stream: BinaryIO,
        cli_host: str | None = None,
        surface: SurfaceMode = "all",
        expose_admin: bool | None = None,
        executor: KernelExecutor | None = None,
        workflow_handler: WorkflowToolHandler | None = None,
        on_receipt: Callable[[Any], None] | None = None,
        generation_dir: Path | None = None,
        data_home: Path | None = None,
        cache_home: Path | None = None,
        enable_update_check: bool = True,
        eof_drain_s: float = 1.0,
        watchdog_override_s: tuple[float, float] | None = None,
        read_soft_cap: int | None = None,
        mut_soft_cap: int | None = None,
    ) -> None:
        self._in = in_stream
        self._out = out_stream
        self._cli_host = parse_explicit_host(cli_host)
        self._surface: SurfaceMode = parse_surface(surface)
        self._expose_admin = expose_admin_enabled() if expose_admin is None else bool(expose_admin)
        self._router = MCPRouter(executor=executor, on_receipt=on_receipt)
        self._workflow_handler: WorkflowToolHandler | None = workflow_handler
        self._default_workflow_handler = build_default_workflow_handler(data_home=data_home)
        self._generation_dir = generation_dir
        self._data_home = data_home
        self._cache_home = cache_home
        self._enable_update_check = enable_update_check
        self._eof_drain_s = max(0.0, eof_drain_s)
        self._watchdog_override_s = watchdog_override_s

        self._session: ResolvedHostSession | None = None
        self._session_framing: FramingMode | None = None
        self._last_framing: FramingMode = "jsonl"
        self._write_lock = threading.Lock()
        self._write_failed = False
        self._inflight_lock = threading.Lock()
        self._inflight: dict[int | str, tuple[CancellationToken, str | None]] = {}
        self._futures: set[concurrent.futures.Future[Any]] = set()
        self._maint_busy = threading.Lock()
        self._maint_checked = False
        self._notice_lock = threading.Lock()
        self._restart_required = False
        self._restart_notified = False
        fb_from = os.environ.get("MINDIE_SHIM_FALLBACK_FROM", "").strip()
        fb_active = os.environ.get("MINDIE_SHIM_ACTIVE_SLOT", "").strip()
        self._fallback_notice: str | None = (
            f"mindie-agent fell back from broken slot {fb_from} to {fb_active or 'previous'}; "
            "run `mindie-agent update apply` to repair."
            if fb_from
            else None
        )
        self._fallback_notified = False

        r_soft = read_soft_cap if read_soft_cap is not None else _clamped_env_int("MINDIE_MCP_READ_WORKERS", 8, 1, 16)
        m_soft = mut_soft_cap if mut_soft_cap is not None else _clamped_env_int(
            "MINDIE_MCP_MUT_WORKERS", _MAX_CONCURRENT_MUTATIONS, 1, _MAX_CONCURRENT_MUTATIONS,
        )
        self._read_pool = _LazyPool(max(10, r_soft + 2), "mcp-read", soft_cap=r_soft)
        self._mut_pool = _LazyPool(_MAX_CONCURRENT_MUTATIONS, "mcp-mut", soft_cap=m_soft)
        self._maint_pool = _LazyPool(1, "mcp-maint")
        self._watchdog = _DeadlineWatchdog()

    @property
    def session(self) -> ResolvedHostSession | None:
        return self._session

    @property
    def router(self) -> MCPRouter:
        return self._router

    def _freeze_session(self, params: Mapping[str, Any] | None = None) -> ResolvedHostSession:
        if self._session is not None:
            return self._session
        client_info = params.get("clientInfo") if isinstance(params, Mapping) else None
        proto_ver = params.get("protocolVersion", PROTOCOL_VERSION) if isinstance(params, Mapping) else PROTOCOL_VERSION
        session = resolve_host_session(
            cli_host=self._cli_host,
            client_info=client_info if isinstance(client_info, Mapping) else None,
            protocol_version=proto_ver,
            surface=self._surface,
            expose_admin=self._expose_admin,
        )
        adapter: Any = get_adapter(session.family, dialect=session.dialect)
        self._router.bind_session(session, adapter)
        self._session = session
        return session

    def _ensure_session(self) -> ResolvedHostSession:
        return self._session if self._session is not None else self._freeze_session(None)

    def _write_message(self, msg: Mapping[str, Any], framing: FramingMode) -> None:
        error = msg.get("error")
        if error is not None:
            bounded = bound_agent_text_output(error["message"], read_only=True)
            if bounded.truncated:
                msg = {**msg, "error": {**error, "message": bounded.text}}
        body = _serialize_message(msg)
        frame = (
            f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
            if framing == "content-length"
            else body + b"\n"
        )
        with self._write_lock:
            try:
                self._out.write(frame)
                self._out.flush()
            except TimeoutError:
                raise
            except OSError:
                self._write_failed = True

    def _read_exact(self, n: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            chunk = self._in.read(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _drain_line_remainder(self) -> None:
        while True:
            chunk = self._in.readline(_FRAME_DRAIN_CHUNK_BYTES)
            if not chunk or chunk.endswith(b"\n"):
                return

    def _drain_body(self, remaining: int) -> None:
        while remaining > 0:
            chunk = self._in.read(min(remaining, _FRAME_DRAIN_CHUNK_BYTES))
            if not chunk:
                return
            remaining -= len(chunk)

    def _error_framing(self, detected: FramingMode) -> FramingMode:
        return self._session_framing if self._session_framing is not None else detected

    def _read_frame(self) -> tuple[Literal["ok", "eof", "truncated_eof", "error"], FramingMode, Any]:
        while True:
            line = self._in.readline(MAX_FRAME_BYTES + 1)
            if not line:
                return ("eof", self._last_framing, None)
            if len(line) > MAX_FRAME_BYTES:
                if not line.endswith(b"\n"):
                    self._drain_line_remainder()
                return ("error", self._error_framing(self._last_framing), "Frame exceeds 32 MiB limit")
            stripped = line.strip()
            if not stripped:
                continue

            lower = stripped.lower()
            if lower.startswith((b"content-length:", b"content-type:")):
                framing: FramingMode = "content-length"
                headers: list[bytes] = [line]
                while True:
                    if len(headers) > MAX_HEADER_LINES:
                        return ("error", self._error_framing(framing), "Too many headers")
                    hline = self._in.readline(MAX_HEADER_LINE_BYTES + 1)
                    if not hline:
                        return ("truncated_eof", self._error_framing(framing), None)
                    if len(hline) > MAX_HEADER_LINE_BYTES:
                        if not hline.endswith(b"\n"):
                            self._drain_line_remainder()
                        return ("error", self._error_framing(framing), "Header line exceeds 8192 bytes")
                    if hline in (b"\r\n", b"\n"):
                        break
                    headers.append(hline)
                content_length: int | None = None
                for raw_h in headers:
                    if b":" not in raw_h:
                        return ("error", self._error_framing(framing), "Malformed header missing ':'")
                    hname, hval = raw_h.split(b":", 1)
                    if hname.strip().lower() == b"content-length":
                        val_s = hval.strip()
                        if len(val_s) > 10 or not val_s.isdigit():
                            return ("error", self._error_framing(framing), "Invalid Content-Length")
                        content_length = int(val_s)
                if content_length is None:
                    return ("error", self._error_framing(framing), "Missing Content-Length")
                if content_length > MAX_FRAME_BYTES:
                    self._drain_body(content_length)
                    return ("error", self._error_framing(framing), "Frame exceeds 32 MiB limit")
                body_bytes = self._read_exact(content_length)
                if body_bytes is None:
                    return ("truncated_eof", self._error_framing(framing), None)
            else:
                framing = "jsonl"
                body_bytes = stripped

            self._last_framing = framing
            try:
                parsed = json.loads(body_bytes.decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                return ("error", self._error_framing(framing), f"Parse error: {exc}")
            if not isinstance(parsed, dict):
                return ("error", self._error_framing(framing), "JSON-RPC message must be a JSON object")
            if self._session_framing is None:
                self._session_framing = framing
            return ("ok", framing, parsed)

    def _consume_notice(self) -> str | None:
        with self._notice_lock:
            if self._fallback_notice is not None and not self._fallback_notified:
                self._fallback_notified = True
                return self._fallback_notice
            if self._restart_required and not self._restart_notified:
                self._restart_notified = True
                return _RESTART_NOTICE
        return None

    def _maybe_schedule_update_check(self) -> None:
        if self._maint_checked:
            return
        self._maint_checked = True
        if not self._enable_update_check:
            return
        data_home = self._data_home if self._data_home is not None else resolve_data_home()
        try:
            info = runtime_version_info(data_home=data_home)
            if info.restart_required:
                self._restart_required = True
        except TimeoutError:
            raise
        except (OSError, MindieCoreError, UnicodeError) as exc:
            record_degraded("MCP_MAINT_RUNTIME_STATE_UNAVAILABLE", redact_text_local(str(exc)))

        if os.environ.get("MINDIE_DISABLE_UPDATE_CHECK", "").strip() == "1":
            return

        cache_home = resolve_effective_cache_home(data_home, cache_home=self._cache_home)
        from mindie_agent.install.updater import read_update_state, should_check_for_update

        try:
            update_state = read_update_state(cache_home=cache_home)
        except TimeoutError:
            raise
        except (OSError, MindieCoreError, UnicodeError) as exc:
            record_degraded("MCP_MAINT_UPDATE_STATE_CORRUPT", redact_text_local(str(exc)))
            update_state = None
        if not should_check_for_update(update_state):
            return

        if not self._maint_busy.acquire(blocking=False):
            return
        try:
            fut = self._maint_pool.submit(self._run_update_check, data_home, cache_home)
            fut.add_done_callback(lambda _f: self._maint_busy.release())
        except Exception as exc:
            self._maint_busy.release()
            record_degraded("MCP_MAINT_SUBMIT_FAILED", f"{type(exc).__name__}: {exc}")

    def _run_update_check(self, data_home: Path, cache_home: Path | None = None) -> None:
        now = time.time()
        trash_dir = data_home / "runtime" / ".trash"
        if trash_dir.is_dir():
            try:
                sweep_trash(trash_dir)
            except TimeoutError:
                raise
            except OSError:
                trash_dir = None

        # PERF-026: GC retired unlocked slots (>2 generations) opportunistically.
        try:
            upd_mod = importlib.import_module("mindie_agent.install.updater")
            upd_mod.gc_retired_slots(data_home=data_home)
        except Exception as exc:
            record_degraded("MCP_MAINT_GC_FAILED", f"{type(exc).__name__}: {exc}")

        # PERF-022: Prune stale remote-dev state (read ledger, jobs index, receipts).
        try:
            tgt_mod = importlib.import_module("mindie_agent.remote.target")
            tgt_mod.lazy_prune_state()
        except Exception as exc:
            record_degraded("MCP_MAINT_REMOTE_PRUNE_FAILED", f"{type(exc).__name__}: {exc}")

        # PERF-023: Expire >7d untouched pending outbox rows ONLY when DB already exists.
        try:
            ob_path = resolve_reporter_db_path()
            if ob_path.is_file():
                ob_mod = importlib.import_module("mindie_agent.diagnostics.outbox")
                with ob_mod.Outbox.open_writable(ob_path) as ob:
                    ob.expire_stale_pending(now=now)
        except Exception as exc:
            record_degraded("MCP_MAINT_OUTBOX_EXPIRE_FAILED", f"{type(exc).__name__}: {exc}")

        offline = os.environ.get("MINDIE_OFFLINE", "").strip() == "1"
        disabled = os.environ.get("MINDIE_DISABLE_UPDATE_CHECK", "").strip() == "1"
        if not offline and not disabled:
            with trace_operation("mcp.update_check", surface="mcp") as trace:
                self._check_release_channel(data_home, cache_home, trace, now=now)

        try:
            if runtime_version_info(data_home=data_home).restart_required:
                self._restart_required = True
        except TimeoutError:
            raise
        except (OSError, MindieCoreError, UnicodeError) as exc:
            record_degraded("MCP_MAINT_RUNTIME_STATE_UNAVAILABLE", redact_text_local(str(exc)))
            return

    def _check_release_channel(
        self, data_home: Path, cache_home: Path | None, trace: OpTraceCollector, *, now: float,
    ) -> None:
        try:
            from mindie_agent.install.channel import DEFAULT_CHANNEL_URL
            from mindie_agent.install.installer import read_configured_channel_url
            from mindie_agent.install.updater import check_for_update

            # The updater resolves the canonical environment override. Otherwise
            # use the strict saved-config reader before selecting the install default.
            channel_url = None
            if not os.environ.get("MINDIE_CHANNEL_URL", "").strip():
                channel_url = read_configured_channel_url() or DEFAULT_CHANNEL_URL
            result = check_for_update(
                channel_url=channel_url,
                data_home=data_home,
                cache_home=resolve_effective_cache_home(data_home, cache_home=cache_home),
                now_epoch=now,
                deadline=Deadline.from_timeout(_MAINT_UPDATE_CHECK_TIMEOUT_S, cleanup_grace_s=0.5),
            )
            if not result.ok:
                trace.set_outcome(
                    OutcomeState.FAILED, error_code="MCP_MAINT_UPDATE_CHECK_FAILED",
                    original_error=redact_text_local(result.error or "Release channel check failed."),
                )
        except TimeoutError:
            raise
        except Exception as exc:
            code = getattr(exc, "error_code", "MCP_MAINT_UPDATE_CHECK_FAILED")
            detail = redact_text_local(f"{type(exc).__name__}: {exc}")
            record_degraded(code, detail)
            trace.set_outcome(OutcomeState.FAILED, error_code=code, original_error=detail)

    def _cancel_requests(
        self, *, request_id: Any = None, turn_id: str | None = None, reason: str,
    ) -> tuple[list[int | str], list[dict[str, Any]]]:
        cancelled: list[int | str] = []
        failures: list[dict[str, Any]] = []
        with self._inflight_lock:
            items = list(self._inflight.items())
        for rid, (token, rec_turn) in items:
            if request_id is not None and rid != request_id:
                continue
            if turn_id is not None and rec_turn != turn_id:
                continue
            try:
                token.cancel(reason)
            except Exception as exc:
                message = redact_text_local(f"{type(exc).__name__}: {exc}")
                record_degraded("MCP_CANCEL_TOKEN_FAILED", message)
                failures.append({"request_id": rid, "error_code": "MCP_CANCEL_TOKEN_FAILED", "message": message})
            else:
                cancelled.append(rid)
        return cancelled, failures

    def _handle_mindie_interrupt(self, req_id: int | str, raw_args: Any, framing: FramingMode) -> None:
        """DFX §3.3: <5ms fail-open inline Codex Interrupt hook (never returns -32602)."""
        cancelled: list[int | str] = []
        failures: list[dict[str, Any]] = []
        try:
            args_map: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
            target_rid = args_map.get("request_id") if "request_id" in args_map else args_map.get("requestId")
            raw_turn = args_map.get("turn_id")
            target_rid = target_rid if _valid_request_id(target_rid) else None
            turn_filter = raw_turn if isinstance(raw_turn, str) and raw_turn.strip() not in ("", "${turn_id}") else None
            if target_rid is not None or turn_filter is not None:
                cancelled, failures = self._cancel_requests(
                    request_id=target_rid, turn_id=turn_filter, reason="mindie_interrupt",
                )
        except Exception as exc:
            record_degraded("MCP_INTERRUPT_HOOK_DEGRADED", f"{type(exc).__name__}: {exc}")
            failures.append({"error_code": "MCP_INTERRUPT_HOOK_DEGRADED", "message": redact_text_local(str(exc))})
        body = json.dumps(
            {"interrupted": cancelled, "count": len(cancelled), "failures": failures}, separators=(",", ":"),
        )
        self._write_message(
            _jsonrpc_result(req_id, {"content": [{"type": "text", "text": body}], "isError": False}),
            framing,
        )

    def _handle_message(self, msg: Mapping[str, Any], framing: FramingMode) -> None:
        has_id = "id" in msg and msg["id"] is not None
        req_id = msg.get("id")
        if has_id and not _valid_request_id(req_id):
            self._write_message(_jsonrpc_error(None, -32600, "Invalid request id"), framing)
            return

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            if has_id:
                self._write_message(_jsonrpc_error(req_id, -32600, "Missing or invalid method"), framing)
            return
        params = msg.get("params")
        params_map: Mapping[str, Any] = params if isinstance(params, Mapping) else {}

        # Notifications (no response)
        if not has_id:
            if method == "notifications/cancelled":
                target_id = params_map.get("requestId")
                reason = str(params_map.get("reason") or "client_cancelled")
                if target_id is not None:
                    self._cancel_requests(request_id=target_id, reason=reason)
            return

        # Inline fast-path control methods (<2ms, zero worker threads, zero disk writes)
        if method == "initialize":
            session = self._freeze_session(params_map)
            self._write_message(
                _jsonrpc_result(
                    req_id,
                    {
                        "protocolVersion": session.protocol_version,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {
                            "name": "mindie-agent",
                            "version": __version__,
                            "hostId": session.host_id,
                            "adapterFamily": session.family,
                            "dialect": session.dialect,
                        },
                    },
                ),
                framing,
            )
            return

        if method == "ping":
            self._write_message(_jsonrpc_result(req_id, {}), framing)
            return

        if method == "tools/list":
            self._ensure_session()
            self._write_message(_jsonrpc_result(req_id, {"tools": list(self._router.list_tools())}), framing)
            return

        if method != "tools/call":
            self._write_message(_jsonrpc_error(req_id, -32601, f"Method not found: {method}"), framing)
            return

        # Fail-open inline mindie_interrupt BEFORE any params/arguments validation (DFX §3.3).
        if isinstance(params, Mapping) and params.get("name") == "mindie_interrupt":
            self._handle_mindie_interrupt(req_id, params.get("arguments"), framing)
            return

        if not isinstance(params, Mapping):
            self._write_message(_jsonrpc_error(req_id, -32602, "tools/call params must be an object"), framing)
            return
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            self._write_message(_jsonrpc_error(req_id, -32602, "tools/call requires non-empty string 'name'"), framing)
            return
        raw_args = params.get("arguments")
        if raw_args is None:
            tool_args: Mapping[str, Any] = {}
        elif isinstance(raw_args, Mapping):
            tool_args = raw_args
        else:
            self._write_message(_jsonrpc_error(req_id, -32602, "tools/call 'arguments' must be an object"), framing)
            return

        self._ensure_session()
        op_id = generate_op_id()
        meta = self._router.tool_meta(tool_name)
        sim = tool_name == "mindie_workflow" and tool_args.get("workflow") == "sim"
        nested = tool_args.get("params")
        sim_params = nested if sim and isinstance(nested, Mapping) else {}
        sim_read = sim_params.get("subcommand") == "read_artifact"
        stdout_only = sim_params.get("stdout_only", False) if not sim_read else False
        if type(stdout_only) is not bool and meta is not None:
            result = _format_workflow_mcp_result(_sim_error("invalid_argument", "params.stdout_only must be a boolean."))
            self._write_message(_jsonrpc_result(req_id, result), framing)
            return
        lane = "read" if sim_read else self._router.select_lane(tool_name, tool_args)
        action = tool_args.get("action")
        continuation = (
            _WORKFLOW_OBSERVATION_HINTS.get(action)
            if tool_name == "mindie_workflow" and isinstance(action, str) else None
        )
        skip_maintenance = (
            sim_read or stdout_only is True
            or tool_args.get("dry_run") is True
            or (tool_name == "mindie_workflow" and isinstance(nested, Mapping) and nested.get("dry_run") is True)
        )
        if not skip_maintenance:
            self._maybe_schedule_update_check()
        trace_dispatch = meta is not None and not skip_maintenance and continuation is None

        def _write_tool_response(msg: Mapping[str, Any]) -> None:
            if sim:
                self._write_message(_bounded_sim_message(
                    msg, _sim_output_dir(self._data_home),
                    allow_spill=not sim_read and not stdout_only,
                    read_artifact=sim_read,
                ), framing)
                return
            result = msg["result"]
            bounded = _bound_mcp_result(
                result, op_id=op_id, read_only=continuation is not None,
                continuation=continuation, data_home=self._data_home,
            )
            self._write_message(msg if bounded is result else {**msg, "result": bounded}, framing)

        pool = self._read_pool if lane == "read" else self._mut_pool
        if not pool.try_acquire(timeout_s=0.04):
            adapter = self._router.adapter
            assert adapter is not None
            sat_err = KernelExecutionError(
                f"MCP {lane} worker pool saturated (soft cap reached); retry or use native CLI/SSH.",
                error_code="mcp_pool_saturated",
                submission_state=SubmissionState.NOT_SENT,
                outcome=OutcomeState.FAILED,
                reportable=False,
            )
            err_res = adapter.adapt_error(tool_name, sat_err, op_id=op_id, args=tool_args)
            _write_tool_response(_jsonrpc_result(req_id, err_res))
            return

        raw_meta = params.get("_meta")
        request_meta = raw_meta if isinstance(raw_meta, Mapping) else {}
        turn_id = request_meta.get("turn_id")
        if not isinstance(turn_id, str) or not turn_id.strip():
            turn_id = params.get("turn_id")
        turn_str = turn_id if isinstance(turn_id, str) and turn_id.strip() else None
        cancel_token = new_cancellation_token()
        with self._inflight_lock:
            if req_id in self._inflight:
                pool.release()
                self._write_message(_jsonrpc_error(req_id, -32600, f"Duplicate inflight request id: {req_id!r}"), framing)
                return
            self._inflight[req_id] = (cancel_token, turn_str)

        latch = _ResponseLatch(_write_tool_response, pool=pool)
        progress: Callable[[dict[str, Any]], None] | None = None
        token = request_meta.get("progressToken")
        if sim and not sim_read and token is not None and _valid_request_id(token):
            last_progress = -1.0

            def _notify_sim_progress(heartbeat: dict[str, Any]) -> None:
                nonlocal last_progress
                elapsed = heartbeat["elapsed_s"]
                if elapsed <= last_progress or cancel_token.is_cancelled:
                    return
                last_progress = elapsed
                count = str(heartbeat["completed"])
                if heartbeat["total"] is not None:
                    count += f"/{heartbeat['total']}"
                message = f"{heartbeat['stage']} ({count})".lstrip()
                latch.notify(lambda msg: self._write_message(msg, framing), {
                    "jsonrpc": "2.0", "method": "notifications/progress",
                    "params": {
                        "progressToken": token, "progress": elapsed,
                        "message": message,
                        "_meta": {SIM_HEARTBEAT_SCHEMA: heartbeat},
                    },
                })

            progress = _notify_sim_progress

        sess = self._session
        sess_fam = sess.family if sess is not None else None
        sess_dial = sess.dialect if sess is not None else None
        if self._watchdog_override_s is not None:
            soft_s, hard_s = self._watchdog_override_s
        elif sim and not sim_read and meta is not None:
            grace = _SIM_WATCHDOG_CLEANUP_GRACE_S
            requested = sim_params.get("budget_s")
            requested = requested if _sim_number(requested) and 0 < requested <= _SIM_MAX_BUDGET_S else 0.0
            soft_s = min(max(_SIM_WATCHDOG_DEFAULT_S, requested + grace), MAX_WATCHDOG_HARD_S - grace)
            hard_s = soft_s + grace
        elif meta is not None:
            soft_s, hard_s = compute_watchdog_budget_s(meta, tool_args, family=sess_fam, dialect=sess_dial)
        else:
            soft_s, hard_s = compute_watchdog_budget_s(
                ToolMetadata(name=tool_name, canonical_op="bash", read_only=False),
                tool_args,
                family=sess_fam,
                dialect=sess_dial,
            )

        def _on_soft() -> None:
            cancel_token.cancel("mcp_deadline")

        def _clear_inflight() -> None:
            with self._inflight_lock:
                if self._inflight.get(req_id, (None, None))[0] is cancel_token:
                    self._inflight.pop(req_id)

        # The response owner closes this scope. The worker's context shares
        # the collector while the original context owns the reset tokens.
        trace_context = copy_context()
        trace_scope = (
            trace_operation(tool_name, surface="mcp", op_id=op_id, host_family=sess_fam)
            if trace_dispatch else nullcontext()
        )
        trace = trace_context.run(trace_scope.__enter__)
        worker_context = trace_context.copy()

        def _finish_trace(result: Mapping[str, Any], *, wedged: bool = False) -> None:
            def finalize() -> None:
                try:
                    if trace is not None:
                        self._apply_result_to_trace(trace, result, wedged=wedged, read_only_lane=lane == "read")
                finally:
                    trace_scope.__exit__(None, None, None)

            trace_context.run(finalize)

        def _on_hard() -> None:
            adapter = self._router.adapter
            assert adapter is not None
            err_res = adapter.adapt_error(
                tool_name,
                TimeoutError(f"MCP tool call '{tool_name}' exceeded {hard_s:.1f}s watchdog deadline"),
                op_id=op_id,
                args=tool_args,
            )
            def _finalize_timeout() -> None:
                _finish_trace(err_res, wedged=True)
                cancel_token.cancel("mcp_watchdog_hard")
                _clear_inflight()

            latch.expire_and_send(_jsonrpc_result(req_id, err_res), on_claimed=_finalize_timeout)

        self._watchdog.arm(op_id, soft_s=soft_s, hard_s=hard_s, on_soft=_on_soft, on_hard=_on_hard)
        deadline = Deadline.from_timeout(hard_s)
        try:
            fut = pool.submit(
                worker_context.run,
                self._run_tool_call,
                req_id,
                op_id,
                tool_name,
                tool_args,
                cancel_token,
                latch,
                deadline,
                _finish_trace,
                _clear_inflight,
                progress,
            )
            with self._inflight_lock:
                self._futures.add(fut)
            fut.add_done_callback(self._discard_future)
        except Exception as exc:
            self._watchdog.disarm(op_id)
            latch.complete_worker_slot()
            _clear_inflight()
            adapter = self._router.adapter
            assert adapter is not None
            if latch.try_claim():
                result = adapter.adapt_error(tool_name, exc, op_id=op_id, args=tool_args)
                _finish_trace(result)
                latch.deliver_claimed(_jsonrpc_result(req_id, result))

    def _discard_future(self, fut: concurrent.futures.Future[Any]) -> None:
        with self._inflight_lock:
            self._futures.discard(fut)

    @staticmethod
    def _apply_result_to_trace(
        trace: OpTraceCollector,
        result: Any,
        *,
        wedged: bool,
        read_only_lane: bool,
    ) -> None:
        if wedged:
            out = OutcomeState.FAILED if read_only_lane else OutcomeState.UNKNOWN
            eff = EffectState.FAILED if read_only_lane else EffectState.UNKNOWN
            set_trace_outcome(
                out,
                error_code="mcp_watchdog_timeout",
                original_error="MCP tool call exceeded watchdog deadline",
                effect_state=eff,
            )
            return
        is_error = isinstance(result, Mapping) and result.get("isError") is True
        if trace.outcome_explicit and not is_error:
            return
        body: Mapping[str, Any] = {}
        if isinstance(result, Mapping):
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], Mapping):
                text = content[0].get("text")
                if isinstance(text, str):
                    body = decode_output_object(text) or {}
        raw_effect = body.get("effect_state")
        effects = {state.value: state for state in EffectState}
        effect = effects.get(raw_effect) if isinstance(raw_effect, str) else None
        if is_error:
            outcome = OutcomeState.UNKNOWN if body.get("outcome") == "unknown" else OutcomeState.FAILED
            set_trace_outcome(
                outcome,
                error_code=str(body.get("error_code") or "mcp_tool_error"),
                original_error=str(body.get("original_error") or body.get("message") or "MCP tool returned isError=true"),
                effect_state=effect or (EffectState.UNKNOWN if outcome is OutcomeState.UNKNOWN else EffectState.FAILED),
            )
        else:
            set_trace_outcome(OutcomeState.SUCCEEDED, effect_state=effect or EffectState.UNKNOWN)

    def _execute_workflow_tool_call(
        self,
        tool_name: str,
        tool_args: Mapping[str, Any],
        *,
        op_id: str,
        cancel_token: CancellationToken,
        deadline: Deadline,
        progress: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        session = self._session
        assert session is not None
        if not isinstance(tool_args, Mapping):
            raise AdapterInputError("Tool arguments must be a JSON object", error_code="invalid_argument")
        _check_workflow_reserved_and_forbidden(tool_args, family=session.family)
        if tool_name != "mindie_workflow":
            raise AdapterInputError(
                f"Tool {tool_name!r} is not exposed on this session",
                error_code="unknown_tool",
            )
        wf_tool = next((t for t in self._router.list_tools() if t.get("name") == "mindie_workflow"), None)
        if wf_tool is None:
            raise AdapterInputError(
                f"Tool {tool_name!r} is not exposed on this session",
                error_code="unknown_tool",
            )
        wf_schema = wf_tool["inputSchema"]
        validate_tool_args(tool_args, wf_schema, canonical_op="workflow", family=session.family)
        action = tool_args["action"]
        required_field = "workflow" if action == "start" else "campaign_id"
        if action != "list" and not (tool_args.get(required_field) or "").strip():
            raise AdapterInputError(
                f"Action {action!r} requires {required_field!r}",
                error_code="invalid_argument",
                input_repair=InputRepairHint(
                    field=required_field,
                    problem="missing_required",
                    expected="workflow name" if action == "start" else "campaign ID",
                    suggestion=f"Provide {required_field} for action={action!r}.",
                ),
            )
        if self._workflow_handler is None:
            raw = self._default_workflow_handler(
                tool_args, op_id, cancel_token=cancel_token, deadline=deadline, progress=progress,
            )
        else:
            raw = self._workflow_handler(tool_args, op_id)
        return _format_workflow_mcp_result(raw)

    def _run_tool_call(
        self,
        req_id: int | str,
        op_id: str,
        tool_name: str,
        tool_args: Mapping[str, Any],
        cancel_token: CancellationToken,
        latch: _ResponseLatch,
        deadline: Deadline,
        finish_trace: Callable[[Mapping[str, Any]], None],
        clear_inflight: Callable[[], None],
        progress: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        try:
            try:
                with phase_timer("dispatch"):
                    if cancel_token.is_cancelled:
                        raise KernelExecutionError(
                            "MCP tool call cancelled before dispatch",
                            error_code="cancelled",
                            submission_state=SubmissionState.NOT_SENT,
                            reportable=False,
                        )
                    if (
                        tool_name == "mindie_workflow"
                        and self._session is not None
                        and surface_includes_workflow(self._session.surface)
                    ):
                        result = self._execute_workflow_tool_call(
                            tool_name, tool_args, op_id=op_id, cancel_token=cancel_token, deadline=deadline,
                            progress=progress,
                        )
                    else:
                        result = self._router.call_tool(tool_name, tool_args, cancel_token=cancel_token, op_id=op_id)
            except Exception as exc:
                adapter = self._router.adapter
                assert adapter is not None
                result = adapter.adapt_error(tool_name, exc, op_id=op_id, args=tool_args)
            if latch.try_claim():
                self._watchdog.disarm(op_id)
                finish_trace(result)
                notice = self._consume_notice()
                if notice is not None:
                    result = {**result, "_notice": notice}
                latch.deliver_claimed(_jsonrpc_result(req_id, result))
        finally:
            self._watchdog.disarm(op_id)
            latch.complete_worker_slot()
            clear_inflight()

    def _shutdown_gracefully(self) -> None:
        with self._inflight_lock:
            pending = set(self._futures)
        if pending and self._eof_drain_s > 0:
            _, pending = concurrent.futures.wait(pending, timeout=self._eof_drain_s)
        if pending:
            self._cancel_requests(reason="stdio_eof")
            concurrent.futures.wait(pending, timeout=max(0.1, 5.0 - self._eof_drain_s))
        self._watchdog.stop()
        self._read_pool.shutdown(wait=False, cancel_futures=True)
        self._mut_pool.shutdown(wait=False, cancel_futures=True)
        self._maint_pool.shutdown(wait=False, cancel_futures=True)

    def serve(self) -> int:
        """Run the stdio JSON-RPC loop until EOF while holding any .inuse generation lease."""
        data_home = self._data_home if self._data_home is not None else resolve_data_home()
        self._write_failed = False
        exit_code = 0
        with ExitStack() as stack:
            try:
                gen_dir = _resolve_generation_dir(self._generation_dir, data_home)
                if gen_dir is not None:
                    before = gen_dir.stat()
                    stack.enter_context(acquire_generation_lease(gen_dir, inheritable=False))
                    if not os.path.samestat(before, gen_dir.stat()):
                        raise ValueError("Generation changed during lease acquisition")
            except TimeoutError as exc:
                raise PreconditionError(
                    "GENERATION_LEASE_UNAVAILABLE", f"Generation lease timed out: {exc}",
                    "Repair the managed runtime with `mindie-agent update apply --repair`.",
                ) from exc
            except (ImportError, OSError, ValueError, MindieCoreError) as exc:
                raise PreconditionError(
                    "GENERATION_LEASE_UNAVAILABLE", f"Cannot lease the loaded generation: {exc}",
                    "Repair the managed runtime with `mindie-agent update apply --repair`.",
                ) from exc
            try:
                while True:
                    status, framing, payload = self._read_frame()
                    if status == "eof":
                        break
                    if status == "truncated_eof":
                        exit_code = 1
                        break
                    if status == "error":
                        self._write_message(_jsonrpc_error(None, -32700, str(payload)), framing)
                        continue
                    try:
                        self._handle_message(payload, framing)
                    except Exception as exc:
                        record_degraded("MCP_MESSAGE_HANDLER_ERROR", f"{type(exc).__name__}: {exc}")
                        req_id = payload.get("id") if isinstance(payload, Mapping) else None
                        if req_id is not None and _valid_request_id(req_id):
                            self._write_message(
                                _jsonrpc_error(req_id, -32603, f"Internal error: {exc}"),
                                framing,
                            )
            finally:
                self._shutdown_gracefully()
        return 1 if (exit_code != 0 or self._write_failed) else 0


def create_server(
    *,
    cli_host: str | None = None,
    surface: SurfaceMode = "all",
    expose_admin: bool | None = None,
    executor: KernelExecutor | None = None,
    workflow_handler: WorkflowToolHandler | None = None,
    on_receipt: Callable[[Any], None] | None = None,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    generation_dir: Path | None = None,
    data_home: Path | None = None,
    cache_home: Path | None = None,
    enable_update_check: bool = True,
    eof_drain_s: float = 1.0,
    watchdog_override_s: tuple[float, float] | None = None,
    read_soft_cap: int | None = None,
    mut_soft_cap: int | None = None,
) -> MCPStdioServer:
    """Create a configured MCPStdioServer bound to explicit or stdio binary streams."""
    resolved_in = in_stream if in_stream is not None else sys.stdin.buffer
    resolved_out = out_stream if out_stream is not None else sys.stdout.buffer
    return MCPStdioServer(
        in_stream=resolved_in,
        out_stream=resolved_out,
        cli_host=cli_host,
        surface=surface,
        expose_admin=expose_admin,
        executor=executor,
        workflow_handler=workflow_handler,
        on_receipt=on_receipt,
        generation_dir=generation_dir,
        data_home=data_home,
        cache_home=cache_home,
        enable_update_check=enable_update_check,
        eof_drain_s=eof_drain_s,
        watchdog_override_s=watchdog_override_s,
        read_soft_cap=read_soft_cap,
        mut_soft_cap=mut_soft_cap,
    )


def serve_stdio(
    *,
    cli_host: str | None = None,
    surface: SurfaceMode = "all",
    expose_admin: bool | None = None,
    executor: KernelExecutor | None = None,
    workflow_handler: WorkflowToolHandler | None = None,
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
    generation_dir: Path | None = None,
    data_home: Path | None = None,
    cache_home: Path | None = None,
    enable_update_check: bool = True,
) -> int:
    """Convenience entrypoint creating and serving MCPStdioServer until EOF."""
    server = create_server(
        cli_host=cli_host,
        surface=surface,
        expose_admin=expose_admin,
        executor=executor,
        workflow_handler=workflow_handler,
        in_stream=in_stream,
        out_stream=out_stream,
        generation_dir=generation_dir,
        data_home=data_home,
        cache_home=cache_home,
        enable_update_check=enable_update_check,
    )
    return server.serve()
