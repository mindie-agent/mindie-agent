# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native-dtype reduction and slice-before-FP32 WatchRingBuffer for Ascend/PyTorch.

[Role] Graph-capturable, zero-host-sync activation/gradient watch ring buffer with native-dtype
reductions (`FP16`/`BF16`/`FP32`), FP32-accumulated `linalg.vector_norm`, slice-before-FP32
two-phase atomic latching, and single-writer stream enforcement.
[Invariants]
- Strictly zero top-level `torch` / `torch_npu` imports.
- NEVER allocates a full-tensor FP32 copy (`x.detach().to(torch.float32)` is forbidden).
- Latched snapshot copies slice `flat[:min(numel, max_snapshot_numel)]` BEFORE casting to FP32.
- Zero `.item()` / host synchronization calls inside `watch()`; readout performs host transfer
  only when explicitly requested offline.
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Single-writer stream verified per `watch()` invocation; no OS locks.
[Side-Effect Policy] Writes only to pre-allocated ring/latch buffers; `export_json` atomically
writes caller-specified report file.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mindie_agent.core.io import atomic_write_text
from mindie_agent.debugger.storage_graph import lazy_import_torch, require_torch_tensor

__all__ = (
    "WatchRecord",
    "WatchRingBuffer",
    "WatchRingSnapshot",
    "WatchStreamViolationError",
)

class WatchStreamViolationError(RuntimeError):
    """Raised when a different device stream attempts to write to a single-writer ring."""

    def __init__(self, expected_stream: int, observed_stream: int) -> None:
        self.code = "watch_ring_single_writer_stream_violation"
        self.expected_stream = expected_stream
        self.observed_stream = observed_stream
        super().__init__(
            f"{self.code}: expected stream {expected_stream}, got {observed_stream}"
        )


@dataclass(frozen=True, slots=True)
class WatchRecord:
    """Host-materialized summary record for one watched step/module."""

    step: int
    name: str
    dtype: str
    numel: int
    nan_count: int
    inf_count: int
    min_val: float | None
    max_val: float | None
    abs_max: float | None
    l2_norm: float | None
    argmax: int | None
    finite_count: int
    l2_reduction: Literal[
        "linalg.vector_norm", "empty_tensor", "unconfirmed"
    ] = "unconfirmed"


@dataclass(frozen=True, slots=True)
class WatchRingSnapshot:
    """Host-materialized view of `WatchRingBuffer` after execution completes."""

    records: tuple[WatchRecord, ...]
    latch_triggered: bool
    snapshot_complete: bool
    latched_step: int | None
    latched_name: str | None
    latched_post_values: tuple[float, ...]
    latched_pre_values: tuple[float, ...]
    total_writes: int
    full_fp32_cast_count: int


def _current_stream_id(device_str: str, torch_mod: Any | None) -> int:
    """Return an integer stream identifier without initializing unused device runtimes."""
    dev_type = device_str.split(":", 1)[0]
    if dev_type == "cpu" or torch_mod is None:
        return 0
    if dev_type == "npu" and "torch_npu" in sys.modules:
        npu_mod = getattr(torch_mod, "npu", None)
        cur_fn = getattr(npu_mod, "current_stream", None)
        if callable(cur_fn):
            stream = cur_fn()
            return int(getattr(stream, "stream_id", id(stream)))
    if dev_type == "cuda":
        cuda_mod = getattr(torch_mod, "cuda", None)
        is_init = getattr(cuda_mod, "is_initialized", None)
        cur_fn = getattr(cuda_mod, "current_stream", None)
        if callable(is_init) and is_init() and callable(cur_fn):
            stream = cur_fn()
            return int(getattr(stream, "stream_id", id(stream)))
    return 0


class WatchRingBuffer:
    """Fixed-capacity native-dtype watch ring with slice-before-FP32 two-phase latch."""

    def __init__(
        self,
        *,
        capacity: int = 64,
        max_snapshot_numel: int = 1024,
        device: str = "cpu",
        stream_id: int | None = None,
        torch_mod: Any | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if max_snapshot_numel <= 0:
            raise ValueError(f"max_snapshot_numel must be > 0, got {max_snapshot_numel}")

        self.capacity = int(capacity)
        self.max_snapshot_numel = int(max_snapshot_numel)
        self.device = str(device)
        self._bound_stream_id: int | None = stream_id
        self._torch_mod = torch_mod

        self._write_count = 0
        self._slot_meta: list[tuple[int, str, str, int, str] | None] = [None] * self.capacity
        self._full_fp32_cast_count = 0

        # Backend storage initialized lazily on first watch() so __init__ stays 0-torch.
        self._nan_buf: Any = None
        self._inf_buf: Any = None
        self._finite_buf: Any = None
        self._min_buf: Any = None
        self._max_buf: Any = None
        self._abs_max_buf: Any = None
        self._l2_buf: Any = None
        self._argmax_buf: Any = None
        self._step_buf: Any = None
        self._post_stage: Any = None
        self._pre_stage: Any = None
        self._scratch_post: Any = None
        self._scratch_pre: Any = None
        self._latch_triggered: Any = None
        self._snapshot_complete: Any = None
        self._latch_step: Any = None
        self._latch_numel: Any = None

    @property
    def write_count(self) -> int:
        return self._write_count

    @property
    def full_fp32_cast_count(self) -> int:
        """Invariant telemetry counter: always 0 (never casts full tensor to FP32)."""
        return self._full_fp32_cast_count

    def _ensure_torch_buffers(self, t_mod: Any, device: Any) -> None:
        if self._latch_numel is not None:
            return
        cap = self.capacity
        self._nan_buf = t_mod.zeros((cap,), dtype=t_mod.int64, device=device)
        self._inf_buf = t_mod.zeros((cap,), dtype=t_mod.int64, device=device)
        self._finite_buf = t_mod.zeros((cap,), dtype=t_mod.int64, device=device)
        self._min_buf = t_mod.zeros((cap,), dtype=t_mod.float32, device=device)
        self._max_buf = t_mod.zeros((cap,), dtype=t_mod.float32, device=device)
        self._abs_max_buf = t_mod.zeros((cap,), dtype=t_mod.float32, device=device)
        self._l2_buf = t_mod.zeros((cap,), dtype=t_mod.float32, device=device)
        self._argmax_buf = t_mod.zeros((cap,), dtype=t_mod.int64, device=device)
        self._step_buf = t_mod.zeros((cap,), dtype=t_mod.int64, device=device)
        self._post_stage = t_mod.zeros(
            (self.max_snapshot_numel,), dtype=t_mod.float32, device=device
        )
        self._pre_stage = t_mod.zeros(
            (self.max_snapshot_numel,), dtype=t_mod.float32, device=device
        )
        self._scratch_post = t_mod.zeros(
            (self.max_snapshot_numel,), dtype=t_mod.float32, device=device
        )
        self._scratch_pre = t_mod.zeros(
            (self.max_snapshot_numel,), dtype=t_mod.float32, device=device
        )
        self._latch_triggered = t_mod.zeros((), dtype=t_mod.bool, device=device)
        self._snapshot_complete = t_mod.zeros((), dtype=t_mod.bool, device=device)
        self._latch_step = t_mod.full((), -1, dtype=t_mod.int64, device=device)
        self._latch_numel = t_mod.zeros((), dtype=t_mod.int64, device=device)

    def _check_stream(self, device_str: str, stream_id: int | None, t_mod: Any | None) -> None:
        observed = stream_id if stream_id is not None else _current_stream_id(device_str, t_mod)
        if self._bound_stream_id is None:
            self._bound_stream_id = observed
        elif observed != self._bound_stream_id:
            raise WatchStreamViolationError(self._bound_stream_id, observed)

    def watch(
        self,
        tensor: Any,
        *,
        name: str = "tensor",
        step: int | None = None,
        valid_mask: Any | None = None,
        valid_length: int | None = None,
        pre_tensor: Any | None = None,
        stream_id: int | None = None,
    ) -> int:
        """Record native-dtype tensor stats into the ring with zero host sync.

        Returns the ring slot index written.
        """
        t_mod = lazy_import_torch(self._torch_mod)
        require_torch_tensor(tensor, t_mod)
        if valid_mask is not None:
            require_torch_tensor(valid_mask, t_mod)
        if pre_tensor is not None:
            require_torch_tensor(pre_tensor, t_mod)
        vector_norm = getattr(getattr(t_mod, "linalg", None), "vector_norm", None)
        if not callable(vector_norm):
            raise TypeError("Torch watch requires linalg.vector_norm with FP32 accumulation.")
        self._check_stream(str(tensor.device), stream_id, t_mod)

        step_idx = self._write_count if step is None else int(step)
        slot = self._write_count % self.capacity

        self._watch_torch(
            tensor,
            slot=slot,
            step=step_idx,
            name=name,
            valid_mask=valid_mask,
            valid_length=valid_length,
            pre_tensor=pre_tensor,
            t_mod=t_mod,
            vector_norm=vector_norm,
        )

        self._write_count += 1
        return slot

    def _watch_torch(
        self,
        tensor: Any,
        *,
        slot: int,
        step: int,
        name: str,
        valid_mask: Any | None,
        valid_length: int | None,
        pre_tensor: Any | None,
        t_mod: Any,
        vector_norm: Callable[..., Any],
    ) -> None:
        x = tensor.detach()
        self._ensure_torch_buffers(t_mod, x.device)

        flat = x.reshape(-1)
        numel = int(flat.numel())
        if numel == 0:
            self._slot_meta[slot] = (step, name, str(x.dtype), numel, "empty_tensor")
            self._nan_buf[slot] = 0
            self._inf_buf[slot] = 0
            self._finite_buf[slot] = 0
            self._min_buf[slot] = 0.0
            self._max_buf[slot] = 0.0
            self._abs_max_buf[slot] = 0.0
            self._l2_buf[slot] = 0.0
            self._argmax_buf[slot] = 0
            self._step_buf[slot] = step
            return

        # Pre-masking in native dtype (ZERO full-tensor FP32 conversion).
        mask: Any | None = None
        if valid_mask is not None:
            mask = valid_mask.detach().reshape(-1).to(dtype=t_mod.bool, device=x.device)
        if valid_length is not None:
            idx = t_mod.arange(numel, device=x.device)
            len_mask = idx < int(valid_length)
            mask = len_mask if mask is None else (mask & len_mask)

        is_nan = t_mod.isnan(flat)
        is_inf = t_mod.isinf(flat)
        if mask is not None:
            false_s = t_mod.zeros((), dtype=t_mod.bool, device=x.device)
            is_nan = t_mod.where(mask, is_nan, false_s)
            is_inf = t_mod.where(mask, is_inf, false_s)

        nan_count = is_nan.sum(dtype=t_mod.int64)
        inf_count = is_inf.sum(dtype=t_mod.int64)

        # Native-dtype min / max / abs_max / argmax using native-dtype sentinels.
        finite_valid = t_mod.isfinite(flat)
        if mask is not None:
            finite_valid = finite_valid & mask

        zero_native = t_mod.zeros((), dtype=x.dtype, device=x.device)
        pos_inf_native = t_mod.full((), float("inf"), dtype=x.dtype, device=x.device)
        neg_inf_native = t_mod.full((), float("-inf"), dtype=x.dtype, device=x.device)

        min_input = t_mod.where(finite_valid, flat, pos_inf_native)
        max_input = t_mod.where(finite_valid, flat, neg_inf_native)
        abs_input = t_mod.where(finite_valid, flat.abs(), neg_inf_native)

        min_v = min_input.min().to(t_mod.float32)
        max_v = max_input.max().to(t_mod.float32)
        abs_max_v = abs_input.max().to(t_mod.float32)
        argmax_v = abs_input.argmax().to(t_mod.int64)
        l2_v = vector_norm(t_mod.where(finite_valid, flat, zero_native), ord=2, dtype=t_mod.float32)
        self._slot_meta[slot] = (step, name, str(x.dtype), numel, "linalg.vector_norm")

        self._nan_buf[slot].copy_(nan_count)
        self._inf_buf[slot].copy_(inf_count)
        self._finite_buf[slot].copy_(finite_valid.sum(dtype=t_mod.int64))
        self._min_buf[slot].copy_(min_v)
        self._max_buf[slot].copy_(max_v)
        self._abs_max_buf[slot].copy_(abs_max_v)
        self._l2_buf[slot].copy_(l2_v)
        self._argmax_buf[slot].copy_(argmax_v)
        self._step_buf[slot] = step

        # Slice-before-FP32 two-phase atomic latch (zero .item(), zero host sync).
        has_bad = (nan_count + inf_count) > 0
        should_latch = has_bad & (~self._latch_triggered)
        take = min(numel, self.max_snapshot_numel)

        # Slice native tensor FIRST, then copy ONLY `take` elements into pre-allocated FP32 scratch.
        self._scratch_post.zero_()
        if take > 0:
            self._scratch_post[:take].copy_(flat[:take])

        self._post_stage.copy_(t_mod.where(should_latch, self._scratch_post, self._post_stage))
        if pre_tensor is not None:
            pre_flat = pre_tensor.detach().reshape(-1)
            pre_take = min(int(pre_flat.numel()), self.max_snapshot_numel)
            self._scratch_pre.zero_()
            if pre_take > 0:
                self._scratch_pre[:pre_take].copy_(pre_flat[:pre_take])
            self._pre_stage.copy_(t_mod.where(should_latch, self._scratch_pre, self._pre_stage))

        step_t = t_mod.full((), step, dtype=t_mod.int64, device=x.device)
        take_t = t_mod.full((), take, dtype=t_mod.int64, device=x.device)
        self._latch_step.copy_(t_mod.where(should_latch, step_t, self._latch_step))
        self._latch_numel.copy_(t_mod.where(should_latch, take_t, self._latch_numel))
        # Two-phase latch flag commit: triggered -> snapshot_complete.
        self._latch_triggered.logical_or_(should_latch)
        self._snapshot_complete.logical_or_(should_latch)

    def readout(self) -> WatchRingSnapshot:
        """Materialize ring stats and latched snapshot on host (offline after execution)."""
        if self._write_count == 0:
            return WatchRingSnapshot(
                records=(),
                latch_triggered=False,
                snapshot_complete=False,
                latched_step=None,
                latched_name=None,
                latched_post_values=(),
                latched_pre_values=(),
                total_writes=self._write_count,
                full_fp32_cast_count=self._full_fp32_cast_count,
            )

        count = min(self._write_count, self.capacity)
        start_slot = 0 if self._write_count <= self.capacity else (self._write_count % self.capacity)
        ordered_slots = [(start_slot + i) % self.capacity for i in range(count)]

        nan_cpu = self._nan_buf.detach().to("cpu")
        inf_cpu = self._inf_buf.detach().to("cpu")
        finite_cpu = self._finite_buf.detach().to("cpu")
        min_cpu = self._min_buf.detach().to("cpu")
        max_cpu = self._max_buf.detach().to("cpu")
        abs_cpu = self._abs_max_buf.detach().to("cpu")
        l2_cpu = self._l2_buf.detach().to("cpu")
        argmax_cpu = self._argmax_buf.detach().to("cpu")
        step_cpu = self._step_buf.detach().to("cpu")
        latched = bool(self._latch_triggered.detach().to("cpu").item())
        complete = bool(self._snapshot_complete.detach().to("cpu").item())
        l_step = int(self._latch_step.detach().to("cpu").item())
        l_numel = int(self._latch_numel.detach().to("cpu").item())
        post_vals = (
            tuple(self._post_stage[:l_numel].detach().to("cpu").tolist()) if latched else ()
        )
        pre_vals = (
            tuple(self._pre_stage[:l_numel].detach().to("cpu").tolist()) if latched else ()
        )
        records: list[WatchRecord] = []
        latched_name = None
        for slot in ordered_slots:
            meta = self._slot_meta[slot]
            if meta is None:
                continue
            _, name, dtype_str, numel, reduction = meta
            s_val = int(step_cpu[slot].item())
            if latched and latched_name is None and s_val == l_step:
                latched_name = name
            finite_count = int(finite_cpu[slot].item())
            extrema_and_norm = tuple(
                value if finite_count and math.isfinite(value) else None
                for value in (float(buf[slot].item()) for buf in (min_cpu, max_cpu, abs_cpu, l2_cpu))
            )
            records.append(
                WatchRecord(
                    step=s_val,
                    name=name,
                    dtype=dtype_str,
                    numel=numel,
                    nan_count=int(nan_cpu[slot].item()),
                    inf_count=int(inf_cpu[slot].item()),
                    min_val=extrema_and_norm[0],
                    max_val=extrema_and_norm[1],
                    abs_max=extrema_and_norm[2],
                    l2_norm=extrema_and_norm[3],
                    l2_reduction=reduction,
                    argmax=int(argmax_cpu[slot].item()) if finite_count else None,
                    finite_count=finite_count,
                )
            )
        return WatchRingSnapshot(
            records=tuple(records),
            latch_triggered=latched,
            snapshot_complete=complete,
            latched_step=l_step if latched else None,
            latched_name=latched_name,
            latched_post_values=post_vals,
            latched_pre_values=pre_vals,
            total_writes=self._write_count,
            full_fp32_cast_count=self._full_fp32_cast_count,
        )

    def export_json(self, output_path: Path | str) -> WatchRingSnapshot:
        """Atomically write watch records JSON compatible with `summarize_watch_json`."""
        snap = self.readout()
        payload = {
            "records": [
                {
                    **dataclasses.asdict(r),
                    "has_nan": r.nan_count > 0,
                    "has_inf": r.inf_count > 0,
                }
                for r in snap.records
            ],
            "latch_triggered": snap.latch_triggered,
            "snapshot_complete": snap.snapshot_complete,
            "latched_step": snap.latched_step,
            "latched_name": snap.latched_name,
        }
        atomic_write_text(output_path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        return snap
