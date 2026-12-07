# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""ACLGraph 3 device primitives: CaptureGuard, AddressTracker, and static-slot Dumper.

[Role] Provides zero-monkey-patch `ACLGraphCaptureGuard`, outside-capture `ACLGraphAddressTracker`,
and HBM-budgeted single-step `index_copy_` `ACLGraphDumper` returning frozen `ACLGraphReport` DTOs.
[Invariants]
- Strictly zero top-level `torch` / `torch_npu` imports.
- `ACLGraphCaptureGuard` uses local `TorchFunctionMode` (0 HBM allocation) and never masks user
  exceptions as `clean`.
- `ACLGraphAddressTracker` fail-fast rejects calls during active graph capture via
  `CaptureModeForbiddenError` BEFORE any host sync.
- `ACLGraphDumper` forbids wildcard `include=("*",)` defaults, requires explicit layer filter,
  enforces `max_hbm_bytes` BEFORE device allocation, and writes only 1 static row per step via
  `index_copy_` validated before capture.
[Timeouts & Locks] Pure in-process device/hook checks; no OS locks or subprocesses.
[Side-Effect Policy] Guard and dumper hooks are always cleanly removed via `detach()` / `close()`.
"""

from __future__ import annotations

import csv
import fnmatch
import importlib
import inspect
import io
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.observability import record_degraded
from mindie_agent.debugger.api import ACLGraphLayerDiff, ACLGraphReport, ACLGraphViolation
from mindie_agent.debugger.storage_graph import (
    StorageEvidence,
    compare_storage_evidence,
    compare_tensors,
    flatten_tree_with_paths,
    is_tensor_like,
    lazy_import_torch,
    parse_storage_evidence,
)

__all__ = (
    "DEFAULT_DUMPER_MAX_HBM_BYTES",
    "ACLGraphAddressTracker",
    "ACLGraphCaptureGuard",
    "ACLGraphCaptureHazardError",
    "ACLGraphDumper",
    "CaptureModeForbiddenError",
    "DumperHbmBudgetExceededError",
    "is_graph_capturing",
)

DEFAULT_DUMPER_MAX_HBM_BYTES = 256 * 1024 * 1024  # 256 MiB
_TORCH_BACKEND_MODULE = "torch"
_FORBIDDEN_WILDCARD_PATTERNS: frozenset[str] = frozenset({"*", "**", ".*", "*.*", "*/**", "**/*"})
_HAZARD_OPS: dict[str, tuple[str, str]] = {
    "item": ("item", "Avoid Tensor.item() host-sync inside graph capture; keep scalar on device."),
    "tolist": ("tolist", "Avoid Tensor.tolist() D2H sync inside graph capture."),
    "__bool__": (
        "__bool__",
        "Avoid data-dependent Python bool(tensor) branching inside graph capture; use torch.where.",
    ),
    "__index__": ("__index__", "Avoid Tensor.__index__() host-sync indexing inside graph capture."),
    "numpy": ("numpy", "Avoid Tensor.numpy() host-sync inside graph capture."),
    "nonzero": (
        "nonzero",
        "Avoid dynamic-shape Tensor.nonzero() inside graph capture; use fixed-capacity masks.",
    ),
}


class ACLGraphCaptureHazardError(RuntimeError):
    """Raised immediately in strict `ACLGraphCaptureGuard` mode upon capture hazard."""

    def __init__(self, violation: ACLGraphViolation) -> None:
        self.code = "aclgraph_capture_hazard"
        self.violation = violation
        super().__init__(f"{self.code} ({violation.kind}): {violation.detail}")


class CaptureModeForbiddenError(RuntimeError):
    """Raised when `ACLGraphAddressTracker` is invoked during active graph capture."""

    def __init__(
        self, context: str = "verify_replay_inputs", *, primitive: str = "ACLGraphAddressTracker"
    ) -> None:
        self.code = "capture_mode_forbidden"
        self.context = context
        super().__init__(
            f"{self.code}: {primitive}.{context}() must run strictly outside graph capture"
        )


class DumperHbmBudgetExceededError(RuntimeError):
    """Raised BEFORE allocating device HBM when `ACLGraphDumper` exceeds `max_hbm_bytes`."""

    def __init__(self, *, required_bytes: int, max_hbm_bytes: int, matched_layers: int) -> None:
        self.code = "dumper_hbm_budget_exceeded"
        self.required_bytes = int(required_bytes)
        self.max_hbm_bytes = int(max_hbm_bytes)
        self.matched_layers = int(matched_layers)
        super().__init__(
            f"{self.code}: matched {self.matched_layers} layers requiring {self.required_bytes} B "
            f"> max_hbm_bytes {self.max_hbm_bytes} B"
        )


def is_graph_capturing(torch_mod: Any | None = None) -> bool:
    """Safely detect active NPU/CUDA graph capture without initializing unused backends."""
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if t_mod is None:
        return False

    if "torch_npu" in sys.modules:
        npu_mod = getattr(t_mod, "npu", None)
        fn = getattr(npu_mod, "is_current_stream_capturing", None)
        if callable(fn) and bool(fn()):
            return True

    cuda_mod = getattr(t_mod, "cuda", None)
    if cuda_mod is not None:
        is_init = getattr(cuda_mod, "is_initialized", None)
        fn = getattr(cuda_mod, "is_current_stream_capturing", None)
        if callable(is_init) and is_init() and callable(fn) and bool(fn()):
            return True

    return False


def _first_user_call_site() -> str | None:
    """Locate the first stack frame outside `mindie_agent.debugger.aclgraph` and `torch`."""
    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        depth = 0
        while cur is not None and depth < 64:
            mod_name = str(cur.f_globals.get("__name__", ""))
            if not (
                mod_name.startswith("mindie_agent.debugger.aclgraph")
                or mod_name.startswith("torch.")
                or mod_name == "torch"
                or mod_name == "contextlib"
            ):
                filename = cur.f_code.co_filename
                func = cur.f_code.co_name
                lineno = cur.f_lineno
                return f"{filename}:{lineno} in {func}"
            cur = cur.f_back
            depth += 1
    finally:
        del frame
    return None


def _is_non_cpu_device(device: Any) -> bool:
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str) and dev_type:
        return dev_type != "cpu"
    return not str(device).startswith("cpu")


def _targets_cpu(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
    if "device" in kwargs and str(kwargs["device"]).startswith("cpu"):
        return True
    for arg in args[1:]:
        if isinstance(arg, str) and arg.startswith("cpu"):
            return True
        dev_type = getattr(arg, "type", None)
        if isinstance(dev_type, str) and dev_type == "cpu":
            return True
    return False


class ACLGraphCaptureGuard:
    """Zero-monkey-patch `TorchFunctionMode` capture hazard guard with strict error honesty."""

    def __init__(self, *, strict: bool = False, torch_mod: Any | None = None) -> None:
        self.strict = bool(strict)
        self._torch_mod = torch_mod
        self._violations: list[ACLGraphViolation] = []
        self._mode: Any = None
        self._error_code: str | None = None
        self._error_message: str | None = None

    @property
    def violations(self) -> tuple[ACLGraphViolation, ...]:
        return tuple(self._violations)

    def record_violation(self, kind: str, detail: str, *, hint: str | None = None) -> None:
        """Record a detected capture hazard (and raise immediately when `strict=True`)."""
        violation = ACLGraphViolation(
            kind=kind,
            detail=detail,
            call_site=_first_user_call_site(),
            hint=hint,
        )
        self._violations.append(violation)
        if self.strict:
            raise ACLGraphCaptureHazardError(violation)

    def check_op(
        self,
        op_name: str,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Inspect a Python tensor operation for ACLGraph capture hazards."""
        kw = kwargs if kwargs is not None else {}
        if op_name in _HAZARD_OPS:
            kind, hint = _HAZARD_OPS[op_name]
            if op_name == "nonzero" and kw.get("as_tuple") is True:
                kind = "nonzero_as_tuple"
            self.record_violation(kind, f"Forbidden host-sync/dynamic op `{op_name}` during capture", hint=hint)
            return

        if op_name == "cpu" and args and _is_non_cpu_device(getattr(args[0], "device", "cpu")):
            self.record_violation(
                "d2h_cpu_transfer",
                "Forbidden non-CPU `.cpu()` transfer during graph capture",
                hint="Keep tensors on NPU device during capture; move to CPU only outside capture.",
            )
            return

        if (
            op_name == "to"
            and args
            and _is_non_cpu_device(getattr(args[0], "device", "cpu"))
            and _targets_cpu(args, kw)
        ):
            self.record_violation(
                "d2h_to_cpu_transfer",
                "Forbidden non-CPU `.to('cpu')` transfer during graph capture",
                hint="Avoid synchronous D2H transfers inside graph capture.",
            )

    def __enter__(self) -> ACLGraphCaptureGuard:
        try:
            t_mod = self._torch_mod
            if t_mod is None:
                t_mod = importlib.import_module(_TORCH_BACKEND_MODULE)
            base_cls = t_mod.overrides.TorchFunctionMode
            guard = self

            class _CaptureGuardMode(base_cls):  # type: ignore[valid-type, misc]
                def __torch_function__(
                    self,
                    func: Any,
                    types_arg: Any,
                    args: tuple[Any, ...] = (),
                    kwargs: dict[str, Any] | None = None,
                ) -> Any:
                    _ = types_arg
                    kw = dict(kwargs) if kwargs is not None else {}
                    fname = getattr(func, "__name__", str(func))
                    guard.check_op(fname, args, kw)
                    return func(*args, **kw)

            mode = _CaptureGuardMode()
            mode.__enter__()
            self._mode = mode
        except (AttributeError, ImportError, RuntimeError, TypeError) as exc:
            self._error_code = "instrumentation_unavailable"
            self._error_message = f"Could not install TorchFunctionMode: {type(exc).__name__}: {exc}"
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        if self._mode is not None:
            mode = self._mode
            self._mode = None
            mode.__exit__(exc_type, exc, tb)
        if exc is not None and not isinstance(exc, ACLGraphCaptureHazardError):
            self._record_failure(exc)
        return False

    def _record_failure(self, exc: BaseException) -> None:
        self._error_code = "user_script_exception"
        self._error_message = f"{type(exc).__name__}: {exc}"

    def report(self) -> ACLGraphReport:
        """Build a frozen `ACLGraphReport` reflecting hazards or user script exceptions honestly."""
        if self._error_code is not None:
            return ACLGraphReport(
                schema="mindie-aclgraph/2",
                primitive="capture_guard",
                status="error",
                violation_count=len(self._violations),
                violations=tuple(self._violations),
                error_code=self._error_code,
                error_message=self._error_message,
            )
        status: Literal["clean", "capture_hazard"] = (
            "capture_hazard" if self._violations else "clean"
        )
        return ACLGraphReport(
            schema="mindie-aclgraph/2",
            primitive="capture_guard",
            status=status,
            violation_count=len(self._violations),
            violations=tuple(self._violations),
        )

    def run_callable(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> tuple[Any | None, ACLGraphReport]:
        """Execute a callable and report capture hazards or user exceptions."""
        result = None
        with self:
            try:
                result = fn(*args, **kwargs)
            except TimeoutError:
                raise
            except ACLGraphCaptureHazardError:
                return None, self.report()
            except Exception as exc:
                self._record_failure(exc)
        return result, self.report()


@dataclass(frozen=True, slots=True)
class _CapturedInputSpec:
    tree_path: str
    data_ptr: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype_name: str
    device: str


def _tensor_to_int_list(tensor: Any, torch_mod: Any | None) -> list[int]:
    """Read integer tensor values strictly outside graph capture."""
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if (
        t_mod is not None
        and isinstance(getattr(t_mod, "Tensor", None), type)
        and isinstance(tensor, t_mod.Tensor)
    ):
        return [int(v) for v in tensor.detach().to("cpu").reshape(-1).tolist()]
    if isinstance(tensor, Sequence) and not isinstance(tensor, str | bytes):
        return [int(v) for v in tensor]
    raise TypeError(f"Expected integer tensor or sequence, got {type(tensor).__name__}")


def _tensor_to_2d_int_rows(tensor: Any, torch_mod: Any | None) -> list[list[int]]:
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if (
        t_mod is not None
        and isinstance(getattr(t_mod, "Tensor", None), type)
        and isinstance(tensor, t_mod.Tensor)
    ):
        cpu_t = tensor.detach().to("cpu")
        if cpu_t.ndim == 1:
            return [[int(v) for v in cpu_t.tolist()]]
        return [[int(v) for v in row] for row in cpu_t.tolist()]
    if isinstance(tensor, Sequence) and tensor and isinstance(tensor[0], Sequence):
        return [[int(v) for v in row] for row in tensor]
    return [_tensor_to_int_list(tensor, torch_mod)]


class ACLGraphAddressTracker:
    """Tracks static input pointers/shapes & KV slot/block_table invariants strictly outside capture."""

    def __init__(self, *, torch_mod: Any | None = None) -> None:
        self._torch_mod = torch_mod
        self._captured_specs: dict[str, _CapturedInputSpec] = {}

    @property
    def captured_paths(self) -> tuple[str, ...]:
        return tuple(self._captured_specs.keys())

    def snapshot_inputs(self, inputs: Any) -> int:
        """Record static tensor addresses & shapes of captured bucket inputs (outside capture)."""
        if is_graph_capturing(self._torch_mod):
            raise CaptureModeForbiddenError("snapshot_inputs")

        leaves, _ = flatten_tree_with_paths(
            inputs, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=self._torch_mod)
        )
        self._captured_specs.clear()
        for path, val in leaves:
            if not is_tensor_like(val, torch_mod=self._torch_mod):
                continue
            self._captured_specs[path] = _CapturedInputSpec(
                tree_path=path,
                data_ptr=int(val.data_ptr()),
                shape=tuple(int(d) for d in val.shape),
                stride=tuple(int(s) for s in val.stride()),
                dtype_name=str(val.dtype),
                device=str(val.device),
            )
        return len(self._captured_specs)

    def verify_replay_inputs(
        self,
        inputs: Any,
        *,
        slot_mapping: Any | None = None,
        kv_cache_capacity: int | None = None,
        num_actual_tokens: int | None = None,
        local_slot_mask: Any | None = None,
        pad_slot_sentinel: int = -1,
        block_table: Any | None = None,
        seq_lens: Any | None = None,
        block_size: int | None = None,
        total_num_blocks: int | None = None,
        swa_window_size: int | None = None,
    ) -> ACLGraphReport:
        """[Cohesive-Pipeline] Verify replay pointer stability, bucket shape, slot_mapping, and block_table invariants.

        MUST be called strictly outside graph capture (`CaptureModeForbiddenError` otherwise).
        """
        if is_graph_capturing(self._torch_mod):
            raise CaptureModeForbiddenError("verify_replay_inputs")

        violations: list[ACLGraphViolation] = []

        # 1 & 2: Static pointer stability + captured bucket shape/dtype/stride alignment.
        leaves, _ = flatten_tree_with_paths(
            inputs, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=self._torch_mod)
        )
        observed_map = {
            path: val for path, val in leaves if is_tensor_like(val, torch_mod=self._torch_mod)
        }
        for path, expected in self._captured_specs.items():
            obs = observed_map.get(path)
            if obs is None:
                violations.append(
                    ACLGraphViolation(
                        kind="shape_mismatch_against_captured_bucket",
                        detail=f"Missing replay tensor at {path}",
                        tree_path=path,
                    )
                )
                continue
            obs_shape = tuple(int(d) for d in obs.shape)
            obs_stride = tuple(int(s) for s in obs.stride())
            obs_dtype = str(obs.dtype)
            obs_ptr = int(obs.data_ptr())
            if obs_shape != expected.shape or obs_stride != expected.stride or obs_dtype != expected.dtype_name:
                violations.append(
                    ACLGraphViolation(
                        kind="shape_mismatch_against_captured_bucket",
                        detail=(
                            f"Captured {(expected.shape, expected.stride, expected.dtype_name)} != "
                            f"replay {(obs_shape, obs_stride, obs_dtype)}"
                        ),
                        tree_path=path,
                    )
                )
            if obs_ptr != expected.data_ptr:
                violations.append(
                    ACLGraphViolation(
                        kind="rebound_pointer",
                        detail=f"Static buffer pointer changed 0x{expected.data_ptr:x} -> 0x{obs_ptr:x}",
                        tree_path=path,
                        hint="Copy replay input in-place into the captured static buffer (.copy_).",
                    )
                )

        # 3 & 4: slot_mapping bounds + unmasked padded slot check (with CP local_slot_mask support).
        if slot_mapping is not None:
            slots = _tensor_to_int_list(slot_mapping, self._torch_mod)
            mask_vals = (
                [bool(v) for v in _tensor_to_int_list(local_slot_mask, self._torch_mod)]
                if local_slot_mask is not None
                else None
            )
            n_slots = len(slots)
            if mask_vals is not None and len(mask_vals) != n_slots:
                violations.append(
                    ACLGraphViolation(
                        kind="local_slot_mask_length_mismatch",
                        detail=f"local_slot_mask has {len(mask_vals)} entries for {n_slots} slots",
                        tree_path="local_slot_mask",
                    )
                )
            active_limit = n_slots if num_actual_tokens is None else min(int(num_actual_tokens), n_slots)

            for idx, slot_val in enumerate(slots):
                is_padded = idx >= active_limit
                if not is_padded and mask_vals is not None and idx >= len(mask_vals):
                    continue
                is_local = is_padded or mask_vals is None or mask_vals[idx]
                if is_padded or not is_local:
                    if slot_val != pad_slot_sentinel:
                        violations.append(
                            ACLGraphViolation(
                                kind="unmasked_padded_slot_mapping",
                                detail=(
                                    f"Padded/non-local position {idx} has slot {slot_val} "
                                    f"(expected sentinel {pad_slot_sentinel})"
                                ),
                                tree_path=f"slot_mapping[{idx}]",
                                hint=f"Fill padded/non-local slot_mapping entries with {pad_slot_sentinel}.",
                            )
                        )
                elif kv_cache_capacity is not None and not (0 <= slot_val < kv_cache_capacity):
                    violations.append(
                        ACLGraphViolation(
                            kind="active_slot_out_of_bounds",
                            detail=(
                                f"Active slot_mapping[{idx}]={slot_val} outside "
                                f"[0, {kv_cache_capacity})"
                            ),
                            tree_path=f"slot_mapping[{idx}]",
                        )
                    )

        # 5 & 6: block_table capacity & bounds (with SWA start_blk support).
        if block_table is not None and seq_lens is not None:
            if block_size is not None and block_size <= 0:
                raise ValueError(f"block_size must be > 0, got {block_size}")
            rows = _tensor_to_2d_int_rows(block_table, self._torch_mod)
            lens = _tensor_to_int_list(seq_lens, self._torch_mod)
            if len(rows) != len(lens):
                violations.append(
                    ACLGraphViolation(
                        kind="block_table_length_mismatch",
                        detail=f"block_table has {len(rows)} rows for {len(lens)} sequence lengths",
                        tree_path="block_table",
                    )
                )
            # A mismatched table has no verified request-to-row correspondence.
            pairs = zip(rows, lens, strict=True) if len(rows) == len(lens) else ()
            for req_idx, (row, seq_len) in enumerate(pairs):
                if block_size is None:
                    break
                needed_blocks = (seq_len + block_size - 1) // block_size if seq_len > 0 else 0
                if swa_window_size is not None and swa_window_size > 0 and seq_len > swa_window_size:
                    start_tok = max(0, seq_len - swa_window_size)
                    start_blk = start_tok // block_size
                else:
                    start_blk = 0
                if needed_blocks > len(row):
                    violations.append(
                        ACLGraphViolation(
                            kind="block_table_capacity_insufficient",
                            detail=(
                                f"Request {req_idx} seq_len={seq_len} needs {needed_blocks} blocks "
                                f"(start_blk={start_blk}), but block_table row has {len(row)} cols"
                            ),
                            tree_path=f"block_table[{req_idx}]",
                        )
                    )
                    continue
                if total_num_blocks is not None:
                    for blk_pos in range(start_blk, needed_blocks):
                        blk_id = row[blk_pos]
                        if not (0 <= blk_id < total_num_blocks):
                            violations.append(
                                ACLGraphViolation(
                                    kind="block_table_out_of_bounds",
                                    detail=(
                                        f"block_table[{req_idx}][{blk_pos}]={blk_id} outside "
                                        f"[0, {total_num_blocks})"
                                    ),
                                    tree_path=f"block_table[{req_idx}][{blk_pos}]",
                                )
                            )

        return ACLGraphReport(
            schema="mindie-aclgraph/2",
            primitive="address_tracker",
            status="violation" if violations else "clean",
            violation_count=len(violations),
            violations=tuple(violations),
        )


def _validate_include_patterns(include: Sequence[str]) -> tuple[str, ...]:
    if not include:
        raise ValueError("wildcard_include_forbidden: explicit non-empty `include` patterns required")
    cleaned: list[str] = []
    for raw in include:
        pat = str(raw).strip()
        if not pat or pat in _FORBIDDEN_WILDCARD_PATTERNS or set(pat) <= {"*", ".", "/"}:
            raise ValueError(
                f"wildcard_include_forbidden: overly broad include pattern {raw!r} is forbidden; "
                "specify explicit layer patterns such as ('model.layers.0.*',)"
            )
        cleaned.append(pat)
    return tuple(cleaned)


class ACLGraphDumper:
    """Graph-capturable static-slot layer dumper using single-step `index_copy_` and HBM budget."""

    def __init__(
        self,
        *,
        include: Sequence[str],
        exclude: Sequence[str] = (),
        max_steps: int = 8,
        max_snapshot_numel: int = 1024,
        max_hbm_bytes: int = DEFAULT_DUMPER_MAX_HBM_BYTES,
        device: str = "cpu",
        torch_mod: Any | None = None,
    ) -> None:
        self.include = _validate_include_patterns(include)
        self.exclude = tuple(str(p) for p in exclude)
        if max_steps <= 0:
            raise ValueError(f"max_steps must be > 0, got {max_steps}")
        if max_snapshot_numel <= 0:
            raise ValueError(f"max_snapshot_numel must be > 0, got {max_snapshot_numel}")
        if max_hbm_bytes <= 0:
            raise ValueError(f"max_hbm_bytes must be > 0, got {max_hbm_bytes}")

        self.max_steps = int(max_steps)
        self.max_snapshot_numel = int(max_snapshot_numel)
        self.max_hbm_bytes = int(max_hbm_bytes)
        self.device = str(device)
        self._torch_mod = torch_mod

        self._matched_layers: list[str] = []
        self._handles: list[Any] = []
        self._slot_buffers: dict[str, Any] = {}
        self._allocated_hbm_bytes = 0

        # Static single-row index_copy_ state (NO _row_indices / _row_mask_scratch / full-table where!)
        self.step_counter: Any = None
        self._max_steps_1d: Any = None
        self._step_idx_1d: Any = None
        self._scratch: Any = None
        self._index_copy_writes = 0

    @property
    def matched_layers(self) -> tuple[str, ...]:
        return tuple(self._matched_layers)

    @property
    def allocated_hbm_bytes(self) -> int:
        return self._allocated_hbm_bytes

    @property
    def index_copy_writes(self) -> int:
        return self._index_copy_writes

    def estimate_required_hbm_bytes(self, matched_layer_count: int) -> int:
        """Compute static HBM requirement BEFORE allocating any device buffer."""
        if matched_layer_count <= 0:
            return 0
        # L slot buffers of (max_steps, max_snapshot_numel) float32 + 1 shared _scratch float32.
        return (matched_layer_count * self.max_steps + 1) * self.max_snapshot_numel * 4

    def _match_modules(self, model: Any) -> list[tuple[str, Any]]:
        matched: list[tuple[str, Any]] = []
        for raw_name, mod in model.named_modules():
            name = str(raw_name)
            if not name:
                continue
            if not any(fnmatch.fnmatch(name, pat) for pat in self.include):
                continue
            if self.exclude and any(fnmatch.fnmatch(name, pat) for pat in self.exclude):
                continue
            matched.append((name, mod))
        return matched

    def attach(self, model: Any) -> tuple[str, ...]:
        """Validate HBM budget FIRST, then allocate static slot buffers and attach forward hooks."""
        self.detach()
        matched = self._match_modules(model)
        required_bytes = self.estimate_required_hbm_bytes(len(matched))
        if required_bytes > self.max_hbm_bytes:
            raise DumperHbmBudgetExceededError(
                required_bytes=required_bytes,
                max_hbm_bytes=self.max_hbm_bytes,
                matched_layers=len(matched),
            )

        self._matched_layers = []
        self._allocated_hbm_bytes = 0
        self._slot_buffers.clear()
        if not matched:
            return ()

        t_mod = lazy_import_torch(self._torch_mod)
        if is_graph_capturing(t_mod):
            raise CaptureModeForbiddenError("attach", primitive="ACLGraphDumper")

        self.step_counter = t_mod.zeros((1,), dtype=t_mod.int64, device=self.device)
        self._max_steps_1d = t_mod.full((1,), self.max_steps, dtype=t_mod.int64, device=self.device)
        self._step_idx_1d = t_mod.zeros((1,), dtype=t_mod.int64, device=self.device)
        self._scratch = t_mod.zeros((self.max_snapshot_numel,), dtype=t_mod.float32, device=self.device)
        slots = {
            name: t_mod.zeros(
                (self.max_steps, self.max_snapshot_numel), dtype=t_mod.float32, device=self.device,
            )
            for name, _ in matched
        }

        # Verify this operator and device combination on private buffers before installing hooks.
        probe = next(iter(slots.values()))
        probe.index_copy_(0, self._step_idx_1d, self._scratch.unsqueeze(0))

        try:
            for name, mod in matched:
                self._handles.append(mod.register_forward_hook(self._make_torch_hook(slots[name], t_mod)))
        except BaseException:
            self.detach()
            raise

        self._slot_buffers = slots
        self._matched_layers = list(slots)
        self._allocated_hbm_bytes = required_bytes
        return tuple(self._matched_layers)

    def _make_torch_hook(self, slot_buf: Any, t_mod: Any) -> Callable[[Any, Any, Any], None]:
        def _hook(_mod: Any, _inputs: Any, output: Any) -> None:
            tensor = output
            if not is_tensor_like(tensor, torch_mod=t_mod):
                leaves, _ = flatten_tree_with_paths(
                    output, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=t_mod)
                )
                tensor = next((v for _, v in leaves if is_tensor_like(v, torch_mod=t_mod)), None)
                if tensor is None:
                    return
            flat = tensor.detach().reshape(-1)
            take = min(int(flat.numel()), self.max_snapshot_numel)
            self._scratch.zero_()
            if take > 0:
                self._scratch[:take].copy_(flat[:take])
            t_mod.remainder(self.step_counter, self._max_steps_1d, out=self._step_idx_1d)
            slot_buf.index_copy_(0, self._step_idx_1d, self._scratch.unsqueeze(0))
            self._index_copy_writes += 1

        return _hook

    def advance_step(self) -> None:
        """Advance the static step counter in-place (0 host sync, graph-capturable)."""
        if self._handles:
            self.step_counter.add_(1)

    def detach(self) -> None:
        """Remove all attached forward hooks."""
        for h in self._handles:
            try:
                h.remove()
            except TimeoutError:
                raise
            except Exception as exc:
                record_degraded("ACLGRAPH_HOOK_DETACH_FAILED", f"{type(exc).__name__}: {exc}")
        self._handles.clear()

    def close(self) -> None:
        """Alias for `detach()` releasing buffers and hooks."""
        self.detach()
        self._slot_buffers.clear()

    def get_slot_buffer(self, layer_path: str) -> Any:
        return self._slot_buffers[layer_path]

    def compare_with_eager(
        self,
        eager_source: ACLGraphDumper | Mapping[str, Any],
        *,
        atol: float = 1e-3,
        rtol: float = 1e-2,
    ) -> ACLGraphReport:
        """Compare graph-captured static slot buffers against eager reference buffers."""
        eager_map: Mapping[str, Any] = (
            eager_source._slot_buffers if isinstance(eager_source, ACLGraphDumper) else eager_source
        )
        diffs: list[ACLGraphLayerDiff] = []
        missing_layers: list[str] = []
        first_divergent: str | None = None

        for layer_path in self._matched_layers:
            if layer_path not in eager_map:
                missing_layers.append(layer_path)
                continue
            graph_buf = self._slot_buffers[layer_path]
            eager_buf = eager_map[layer_path]

            metrics = compare_tensors(
                eager_buf, graph_buf, atol=atol, rtol=rtol, torch_mod=self._torch_mod
            )

            diverged = metrics.numeric_issue != "none"
            if diverged and first_divergent is None:
                first_divergent = layer_path
            diffs.append(
                ACLGraphLayerDiff(
                    module_path=layer_path,
                    status="diverged" if diverged else "ok",
                    mismatch_count=metrics.mismatch_count,
                    max_abs_err=metrics.max_abs_err,
                    rel_l2_err=metrics.rel_l2_err,
                    ulp_max=metrics.ulp_max,
                    nonfinite_mismatch_count=metrics.nonfinite_mismatch_count,
                )
            )

        status: Literal["error", "diverged", "ok"] = (
            "error" if missing_layers else "diverged" if first_divergent is not None else "ok"
        )
        return ACLGraphReport(
            schema="mindie-aclgraph/2",
            primitive="dumper",
            status=status,
            first_divergent_layer=first_divergent,
            layer_diffs=tuple(diffs),
            allocated_hbm_bytes=self._allocated_hbm_bytes,
            max_hbm_bytes=self.max_hbm_bytes,
            error_code="missing_eager_layers" if missing_layers else None,
            error_message=f"Missing eager layers: {', '.join(missing_layers)}" if missing_layers else None,
        )

@dataclass(frozen=True, slots=True)
class GraphLaunchEvidence:
    graph_mode: str | None
    capture_sizes: tuple[int, ...] | None
    launch_blocking: bool | None


@dataclass(frozen=True, slots=True)
class ArchivedCaptureGuardReport:
    status: Literal["clean", "capture_hazard", "insufficient_evidence"]
    operations_checked: int
    unevaluated_transfers: int
    violations: tuple[ACLGraphViolation, ...]
    launch: GraphLaunchEvidence | None


@dataclass(frozen=True, slots=True)
class GraphReplayEvent:
    sequence: int
    operation: str
    phase: Literal["capture", "replay"]
    graph_id: str | None
    timestamp: int | float | None
    pointer_stable: bool | None


@dataclass(frozen=True, slots=True)
class ArchivedReplayReport:
    status: Literal["observed", "insufficient_evidence"]
    source_kind: Literal["event_trace", "kernel_csv"]
    records_scanned: int
    captures_observed: int
    replays_observed: int
    replays_with_pointer_evidence: int
    pointer_stable: bool | None
    sequence: tuple[GraphReplayEvent, ...]
    launch: GraphLaunchEvidence | None


_GRAPH_CAPTURE_APIS = {"capture", "aclmdlricaptureend", "rtstreamendcapture"}
_GRAPH_REPLAY_APIS = {"replay", "aclmdlriexecuteasync", "aclmdlriexecute", "aclrtlaunchgraph", "npugraph::replay"}


def _archived_records(payload: object, *, operations: bool = False) -> list[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        keys = ("operations", "events", "traceEvents") if operations else ("events", "traceEvents")
        for key in keys:
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, list) or any(not isinstance(item, Mapping) for item in payload):
        raise ValueError("Graph evidence requires an array of operation or trace event objects.")
    return payload


def _graph_launch_evidence(payload: object) -> GraphLaunchEvidence | None:
    if not isinstance(payload, Mapping):
        return None
    env = payload.get("env", {})
    if not isinstance(env, Mapping):
        raise ValueError("Graph launch env must be a JSON object.")
    blocking_value = env.get("ASCEND_LAUNCH_BLOCKING")
    blocking = None
    if blocking_value is not None:
        if type(blocking_value) not in (str, int, bool) or str(blocking_value).lower() not in {"0", "1", "false", "true"}:
            raise ValueError("ASCEND_LAUNCH_BLOCKING evidence must be 0, 1, false or true.")
        blocking = str(blocking_value).lower() in {"1", "true"}

    config = payload
    if "serve_argv" in payload:
        argv = payload["serve_argv"]
        if type(argv) is not list or any(type(arg) is not str for arg in argv):
            raise ValueError("Graph launch serve_argv must be an array of command arguments.")
        if "--compilation-config" in argv:
            i = argv.index("--compilation-config") + 1
            if i == len(argv):
                raise ValueError("The recorded --compilation-config argument has no value.")
            config = json.loads(argv[i])
            if not isinstance(config, Mapping):
                raise ValueError("The recorded --compilation-config must be a JSON object.")

    mode, sizes = config.get("cudagraph_mode"), config.get("cudagraph_capture_sizes")
    if mode is not None and (type(mode) is not str or not mode):
        raise ValueError("Graph launch cudagraph_mode must be a nonempty string.")
    if sizes is not None and (type(sizes) is not list or any(type(x) is not int or x <= 0 for x in sizes)):
        raise ValueError("Graph launch capture sizes must be an array of positive integers.")
    if mode is None and sizes is None and blocking is None:
        return None
    return GraphLaunchEvidence(mode.upper() if mode is not None else None, tuple(sizes) if sizes is not None else None, blocking)


def inspect_capture_operations(payload: object) -> ArchivedCaptureGuardReport:
    """Evaluate recorded capture operations using the live guard's restriction checks."""
    launch = _graph_launch_evidence(payload)
    declared = isinstance(payload, Mapping) and "operations" in payload
    has_trace = not isinstance(payload, Mapping) or any(key in payload for key in ("operations", "events", "traceEvents"))
    operations = _archived_records(payload, operations=True) if has_trace else ()
    guard = ACLGraphCaptureGuard()
    checked = unevaluated = 0
    if launch is not None and launch.launch_blocking and launch.graph_mode not in (None, "NONE"):
        guard.record_violation(
            "launch_blocking", "ASCEND_LAUNCH_BLOCKING was enabled in the recorded graph launch configuration.",
            hint="Set ASCEND_LAUNCH_BLOCKING=0 for graph capture.",
        )
    for event in operations:
        if event.get("capture", declared) is not True:
            continue
        op = event.get("op", event.get("name"))
        if type(op) is not str or not op:
            raise ValueError("A captured operation must supply an operation name.")
        op = op.removeprefix("Tensor.")
        args = ()
        kwargs = {}
        if op in {"to", "cpu"}:
            source = event.get("source_device")
            target = "cpu" if op == "cpu" else event.get("target_device")
            if type(source) is not str or type(target) is not str:
                unevaluated += 1
                continue
            args = (SimpleNamespace(device=source),)
            kwargs["device"] = target
        if event.get("as_tuple") is True:
            kwargs["as_tuple"] = True
        guard.check_op(op, args, kwargs)
        checked += 1
    report = guard.report()
    status: Literal["clean", "capture_hazard", "insufficient_evidence"] = "clean"
    if report.violations:
        status = "capture_hazard"
    elif not checked or unevaluated:
        status = "insufficient_evidence"
    return ArchivedCaptureGuardReport(
        status, checked, unevaluated,
        tuple(replace(item, call_site=None) for item in report.violations), launch,
    )


def inspect_graph_replay(payload: object, *, configuration: object = None) -> ArchivedReplayReport:
    """Report graph events observed in an archive and check recorded input addresses when paired."""
    records = _archived_records(payload)
    observed = []
    for event in records:
        if event.get("ph") not in (None, "X", "B", "i", "I"):
            continue
        op = event.get("op", event.get("name"))
        if type(op) is not str:
            continue
        api = op.casefold()
        phase: Literal["capture", "replay"]
        if api in _GRAPH_CAPTURE_APIS:
            phase = "capture"
        elif api in _GRAPH_REPLAY_APIS:
            phase = "replay"
        else:
            continue
        args = event.get("args", {})
        if not isinstance(args, Mapping):
            raise ValueError("Archived graph event args must be an object.")
        identity = event.get("graph_id", args.get("graph_id"))
        if identity is not None and type(identity) not in (str, int):
            raise ValueError("Recorded graph IDs must be strings or integers.")
        timestamp = event.get("ts")
        if timestamp is not None and (type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
            raise ValueError("Recorded graph timestamps must be finite numbers.")
        raw_storage = event.get("storage", args.get("storage"))
        snapshot = parse_storage_evidence(raw_storage) if raw_storage is not None else None
        graph_id = str(identity) if identity is not None else None
        observed.append((op, phase, graph_id, timestamp, snapshot))

    if observed and all(row[3] is not None for row in observed):
        observed.sort(key=lambda row: row[3])
    captures: dict[tuple[str, str], StorageEvidence] = {}
    events = []
    for op, phase, graph_id, timestamp, snapshot in observed:
        stable = None
        if graph_id is not None and snapshot is not None:
            key = (snapshot.scope, graph_id)
            if phase == "capture":
                captures[key] = snapshot
            elif key in captures:
                changes = compare_storage_evidence(captures[key], snapshot)
                if any(change.identity == "rebound" for change in changes):
                    stable = False
                elif all(change.identity in {"same_allocation", "same_address"} for change in changes):
                    stable = True
        events.append(GraphReplayEvent(len(events), op, phase, graph_id, timestamp, stable))

    replays = [event for event in events if event.phase == "replay"]
    checked = [event.pointer_stable for event in replays if event.pointer_stable is not None]
    stable = False if False in checked else (True if replays and len(checked) == len(replays) else None)
    return ArchivedReplayReport(
        "observed" if replays else "insufficient_evidence", "event_trace", len(records),
        len(events) - len(replays), len(replays), len(checked), stable, tuple(events),
        _graph_launch_evidence(configuration),
    )


def inspect_kernel_replay_csv(path: Path, *, configuration: object = None) -> ArchivedReplayReport:
    """Count captured kernel rows, which do not establish graph replay or pointer identity."""
    artifact = safe_read_bounded(path, root=path.resolve().parent, max_bytes=50 * 1024 * 1024)
    if artifact.truncated:
        raise ValueError("Graph kernel CSV exceeds the 50 MiB input limit.")
    reader = csv.DictReader(io.StringIO(artifact.data.decode("utf-8-sig")), strict=True)
    required_fields = {"Name", "Task ID", "Stream ID"}
    try:
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError("Expected a profiler kernel CSV with Name, Task ID and Stream ID fields.")
        count = 0
        for row in reader:
            if any(not row[key] for key in required_fields):
                raise ValueError(f"Missing kernel evidence in CSV row {reader.line_num}.")
            count += 1
    except csv.Error as exc:
        raise ValueError(f"Invalid profiler kernel CSV: {exc}") from exc
    return ArchivedReplayReport(
        "insufficient_evidence", "kernel_csv", count, 0, 0, 0, None, (), _graph_launch_evidence(configuration),
    )
