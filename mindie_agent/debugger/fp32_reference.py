# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""True-FP32 sandboxed reference execution with P0 NPU guard, Mode-based promotion, and 2x HBM cap.

[Role] Executes a target callable or module in a thread/context-local FP32 reference sandbox
using `TorchFunctionMode` + `TorchDispatchMode` (ZERO global `torch.Tensor.*` monkey-patching),
strict `"torch_npu" in sys.modules` autocast guard, 2x HBM fail-fast budget enforcement, and
honest `partial_fp32_coverage` reporting whenever custom C++ / `torch_npu` ops run.
[Invariants]
- Strictly zero top-level `torch` / `torch_npu` imports.
- P0 guard: NEVER calls `torch.autocast("npu", ...)` unless `"torch_npu" in sys.modules` AND
  `torch.npu.is_initialized()` is True (0 MiB NPU HBM delta on CPU paths).
- ZERO global mutation of `torch.Tensor.to`, `torch.Tensor.half`, `torch.Tensor.bfloat16`, etc.
- Fail-fast `Fp32MemoryBudgetExceededError` BEFORE allocating any FP32 buffers when
  `estimated_extra_fp32_bytes > memory_budget_bytes`.
- Detects mixed-dtype storage aliasing (`MixedDtypeStorageAliasError`).
- Emits `partial_fp32_coverage=True` + `uncovered_custom_ops` + warnings whenever non-ATen/prims
  extension ops (`npu::`, `torch_npu::`, `_C_ascend::`, `vllm::`, etc.) are dispatched.
[Timeouts & Locks] Pure in-process context-local mode stack; no global locks or subprocesses.
[Side-Effect Policy] Strictly context-local; exits restore autocast and mode stack completely.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from mindie_agent.debugger.api import Fp32ReferenceReport
from mindie_agent.debugger.storage_graph import (
    StorageGraph,
    compare_tensors,
    flatten_tree_with_paths,
    is_tensor_like,
    lazy_import_torch,
    map_tree,
    storage_identity,
)

__all__ = (
    "Fp32MemoryBudgetExceededError",
    "Fp32SandboxState",
    "MixedDtypeStorageAliasError",
    "active_autocast_device_types",
    "check_fp32_memory_budget",
    "fp32_reference_context",
    "is_standard_aten_op",
    "run_fp32_reference",
)

_LOW_PREC_DTYPE_NAMES: frozenset[str] = frozenset({"float16", "bfloat16", "half"})
_STANDARD_OP_PREFIXES: tuple[str, ...] = ("aten::", "aten.", "prims::", "prims.", "_ops.aten.", "_ops.prims.")
_FACTORY_FN_NAMES: frozenset[str] = frozenset(
    {"zeros", "ones", "empty", "full", "tensor", "arange", "linspace", "randn", "rand", "zeros_like", "ones_like", "empty_like", "full_like"}
)


class Fp32MemoryBudgetExceededError(RuntimeError):
    """Fail-fast error raised before allocating FP32 mirrors when budget would be exceeded."""

    def __init__(self, *, estimated_bytes: int, budget_bytes: int) -> None:
        self.code = "fp32_memory_budget_exceeded"
        self.estimated_bytes = int(estimated_bytes)
        self.budget_bytes = int(budget_bytes)
        super().__init__(
            f"{self.code}: estimated extra FP32 bytes {self.estimated_bytes} > "
            f"budget {self.budget_bytes}"
        )


class MixedDtypeStorageAliasError(RuntimeError):
    """Raised when one physical storage is aliased under two incompatible logical float dtypes."""

    def __init__(self, *, storage_ident: tuple[str, int, int], existing_dtype: str, new_dtype: str) -> None:
        self.code = "mixed_dtype_storage_alias"
        self.storage_ident = storage_ident
        self.existing_dtype = existing_dtype
        self.new_dtype = new_dtype
        super().__init__(
            f"{self.code}: storage {storage_ident} aliased as both {existing_dtype} and {new_dtype}"
        )


@dataclass(slots=True)
class Fp32SandboxState:
    """Mutable per-context telemetry recorded inside `fp32_reference_context`."""

    autocast_devices_disabled: tuple[str, ...] = ()
    storage_real_dtype: dict[tuple[str, int, int], str] = None  # type: ignore[assignment]
    promoted_call_count: int = 0
    observed_custom_ops: set[str] = None  # type: ignore[assignment]
    warnings: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.storage_real_dtype is None:
            self.storage_real_dtype = {}
        if self.observed_custom_ops is None:
            self.observed_custom_ops = set()
        if self.warnings is None:
            self.warnings = []

    def record_storage_dtype(self, ident: tuple[str, int, int], logical_dtype: str) -> None:
        prev = self.storage_real_dtype.get(ident)
        if prev is not None and prev != logical_dtype:
            raise MixedDtypeStorageAliasError(
                storage_ident=ident, existing_dtype=prev, new_dtype=logical_dtype
            )
        self.storage_real_dtype[ident] = logical_dtype

    def record_dispatched_op(self, op_name: str) -> None:
        if not is_standard_aten_op(op_name):
            self.observed_custom_ops.add(op_name)


def _dtype_short_name(dtype: Any) -> str:
    raw = str(dtype)
    return raw[len("torch.") :] if raw.startswith("torch.") else raw


def _is_low_prec_dtype(dtype: Any) -> bool:
    if dtype is None:
        return False
    return _dtype_short_name(dtype) in _LOW_PREC_DTYPE_NAMES


def is_standard_aten_op(op_name: str) -> bool:
    """Return True iff `op_name` belongs to standard PyTorch `aten` or `prims` namespaces."""
    normalized = str(op_name).strip()
    if normalized.startswith(_STANDARD_OP_PREFIXES):
        return True
    # Also accept `<OpOverload(op='aten.add.Tensor')>` string representations.
    return "aten." in normalized or "aten::" in normalized or "prims." in normalized or "prims::" in normalized


def active_autocast_device_types(torch_mod: Any) -> tuple[str, ...]:
    """Return ONLY already-initialized device types safe for `torch.autocast(..., enabled=False)`.

    P0 Guard: NEVER includes `"npu"` unless `"torch_npu" in sys.modules` AND
    `torch.npu.is_initialized()` is True — eliminating accidental NPU context creation on CPU.
    """
    devices: list[str] = ["cpu"]
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is not None:
        is_cuda_init = getattr(cuda_mod, "is_initialized", None)
        if callable(is_cuda_init) and is_cuda_init():
            devices.append("cuda")
    if "torch_npu" in sys.modules:
        npu_mod = getattr(torch_mod, "npu", None)
        if npu_mod is not None:
            is_npu_init = getattr(npu_mod, "is_initialized", None)
            if callable(is_npu_init) and is_npu_init():
                devices.append("npu")
    return tuple(devices)


def check_fp32_memory_budget(
    tree: Any,
    *,
    memory_budget_bytes: int | None = None,
    max_multiplier: float = 2.0,
    available_hbm_bytes: int | None = None,
    raise_on_exceed: bool = True,
    torch_mod: Any | None = None,
) -> tuple[int, int, bool]:
    """Audit deduplicated low-precision storages BEFORE allocating any FP32 buffers.

    Returns `(estimated_extra_fp32_bytes, effective_budget_bytes, within_budget)`.
    When `raise_on_exceed=True` and budget is exceeded, raises `Fp32MemoryBudgetExceededError`
    immediately without allocating any FP32 tensor.
    """
    if max_multiplier <= 0.0:
        raise ValueError(f"max_multiplier must be > 0, got {max_multiplier}")
    if memory_budget_bytes is not None and memory_budget_bytes < 0:
        raise ValueError(f"memory_budget_bytes must be >= 0, got {memory_budget_bytes}")

    snap = StorageGraph.capture(
        tree,
        capture_full_storage=False,
        max_snapshot_bytes=sys.maxsize,
        include_payload=False,
        torch_mod=torch_mod,
    )
    low_prec_keys: set[str] = set()
    storage_logical_dtype: dict[str, str] = {}

    for view in snap.views:
        if view.dtype_name in _LOW_PREC_DTYPE_NAMES:
            prev = storage_logical_dtype.get(view.storage_key)
            if prev is not None and prev != view.dtype_name:
                # Find block identity for precise mixed-dtype alias error.
                block = next(b for b in snap.blocks if b.storage_key == view.storage_key)
                raise MixedDtypeStorageAliasError(
                    storage_ident=(block.device, block.data_ptr, block.orig_storage_nbytes),
                    existing_dtype=prev,
                    new_dtype=view.dtype_name,
                )
            storage_logical_dtype[view.storage_key] = view.dtype_name
            low_prec_keys.add(view.storage_key)

    low_prec_blocks = [b for b in snap.blocks if b.storage_key in low_prec_keys]
    low_prec_bytes = sum(b.orig_storage_nbytes for b in low_prec_blocks)
    baseline_bytes = snap.total_captured_bytes + sum(
        b.orig_storage_nbytes - b.captured_nbytes for b in low_prec_blocks
    )
    # Each 2-byte FP16/BF16 element requires a 4-byte FP32 mirror (2x low-precision bytes).
    estimated_extra = low_prec_bytes * 2

    default_budget = int(baseline_bytes * max_multiplier)
    effective_budget = default_budget
    if memory_budget_bytes is not None:
        effective_budget = min(effective_budget, int(memory_budget_bytes)) if baseline_bytes > 0 else int(memory_budget_bytes)
    if available_hbm_bytes is not None:
        effective_budget = min(effective_budget, max(0, int(available_hbm_bytes)))

    within = estimated_extra <= effective_budget
    if not within and raise_on_exceed:
        raise Fp32MemoryBudgetExceededError(
            estimated_bytes=estimated_extra, budget_bytes=effective_budget
        )
    return (estimated_extra, effective_budget, within)


def _build_fp32_function_mode(torch_mod: Any, state: Fp32SandboxState) -> Any:
    """Construct a context-local `TorchFunctionMode` subclass without mutating global Tensor methods."""
    overrides_mod = getattr(torch_mod, "overrides", None)
    base_cls = getattr(overrides_mod, "TorchFunctionMode", None)
    if base_cls is None:
        return contextlib.nullcontext()

    fp32_dtype = getattr(torch_mod, "float32", "float32")
    tensor_cls = getattr(torch_mod, "Tensor", None)
    tensor_to = getattr(tensor_cls, "to", None) if tensor_cls is not None else None
    tensor_half = getattr(tensor_cls, "half", None) if tensor_cls is not None else None
    tensor_bf16 = getattr(tensor_cls, "bfloat16", None) if tensor_cls is not None else None
    tensor_type = getattr(tensor_cls, "type", None) if tensor_cls is not None else None

    class _Fp32FunctionMode(base_cls):  # type: ignore[valid-type, misc]
        def __torch_function__(
            self,
            func: Any,
            types_arg: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            kw = dict(kwargs) if kwargs is not None else {}
            fname = getattr(func, "__name__", str(func))

            # Intercept Tensor.half() / Tensor.bfloat16() (out-of-place casts do NOT alias input storage)
            if func is tensor_half or fname == "half":
                state.promoted_call_count += 1
                if args and is_tensor_like(args[0], torch_mod=torch_mod):
                    return args[0].to(dtype=fp32_dtype)
            if func is tensor_bf16 or fname == "bfloat16":
                state.promoted_call_count += 1
                if args and is_tensor_like(args[0], torch_mod=torch_mod):
                    return args[0].to(dtype=fp32_dtype)

            # Intercept Tensor.to(...) low-precision downcast
            if func is tensor_to or fname == "to":
                new_args = list(args)
                rewrote = False
                if "dtype" in kw and _is_low_prec_dtype(kw["dtype"]):
                    kw["dtype"] = fp32_dtype
                    rewrote = True
                for i in range(1, len(new_args)):
                    if _is_low_prec_dtype(new_args[i]):
                        new_args[i] = fp32_dtype
                        rewrote = True
                if rewrote:
                    state.promoted_call_count += 1
                    args = tuple(new_args)

            # Intercept Tensor.type("torch.HalfTensor" / "torch.BFloat16Tensor")
            elif (func is tensor_type or fname == "type") and len(args) >= 2 and isinstance(args[1], str):
                low_str = args[1].lower()
                if "half" in low_str or "bfloat16" in low_str:
                    state.promoted_call_count += 1
                    if is_tensor_like(args[0], torch_mod=torch_mod):
                        return args[0].to(dtype=fp32_dtype)

            # Intercept factory functions passing dtype=float16/bfloat16
            elif fname in _FACTORY_FN_NAMES and "dtype" in kw and _is_low_prec_dtype(kw["dtype"]):
                state.promoted_call_count += 1
                kw["dtype"] = fp32_dtype

            return func(*args, **kw)

    return _Fp32FunctionMode()


def _build_fp32_dispatch_mode(torch_mod: Any, state: Fp32SandboxState) -> Any:
    """Construct an inner `TorchDispatchMode` promoting ATen downcasts & auditing custom ops."""
    utils_mod = getattr(torch_mod, "utils", None)
    py_disp = getattr(utils_mod, "_python_dispatch", None)
    base_cls = getattr(py_disp, "TorchDispatchMode", None)
    if base_cls is None:
        return contextlib.nullcontext()

    fp32_dtype = getattr(torch_mod, "float32", "float32")

    class _Fp32DispatchMode(base_cls):  # type: ignore[valid-type, misc]
        def __torch_dispatch__(
            self,
            func: Any,
            types_arg: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            _ = types_arg
            op_name = str(func)
            state.record_dispatched_op(op_name)
            kw = dict(kwargs) if kwargs is not None else {}

            if (
                "aten._to_copy" in op_name or "aten.to.dtype" in op_name
            ) and "dtype" in kw and _is_low_prec_dtype(kw["dtype"]):
                state.promoted_call_count += 1
                kw["dtype"] = fp32_dtype
            return func(*args, **kw)

    return _Fp32DispatchMode()


@contextlib.contextmanager
def fp32_reference_context(
    *,
    torch_mod: Any | None = None,
) -> Any:
    """Context manager enabling P0-guarded autocast disable + local FunctionMode/DispatchMode stack.

    Strictly ZERO global `torch.Tensor.*` monkey-patching; safe for concurrent threads.
    """
    t_mod = lazy_import_torch(torch_mod)
    state = Fp32SandboxState()
    dev_types = active_autocast_device_types(t_mod)
    state.autocast_devices_disabled = dev_types

    with contextlib.ExitStack() as stack:
        autocast_fn = getattr(t_mod, "autocast", None)
        if callable(autocast_fn):
            for dev in dev_types:
                stack.enter_context(autocast_fn(device_type=dev, enabled=False))
        # Outer: FunctionMode, Inner: DispatchMode (exact DES-06 §4.3.B stacking order).
        stack.enter_context(_build_fp32_function_mode(t_mod, state))
        stack.enter_context(_build_fp32_dispatch_mode(t_mod, state))
        yield state


def _promote_tree_to_fp32(
    tree: Any,
    state: Fp32SandboxState,
    torch_mod: Any,
    *,
    isolate_copies: bool = False,
) -> Any:
    """Promote low-precision tensors in `tree` to FP32 while enforcing mixed-dtype alias checks."""
    fp32_dtype = getattr(torch_mod, "float32", "float32")
    promoted_by_storage: dict[tuple[str, int, int], Any] = {}

    def _convert(_path: str, val: Any) -> Any:
        if not is_tensor_like(val, torch_mod=torch_mod):
            return val
        dname = _dtype_short_name(val.dtype)
        if dname not in _LOW_PREC_DTYPE_NAMES:
            if isolate_copies:
                clone_fn = getattr(val, "clone", None)
                if callable(clone_fn):
                    return val.detach().clone() if callable(getattr(val, "detach", None)) else clone_fn()
            return val
        ident = storage_identity(val)
        state.record_storage_dtype(ident, dname)
        storage_shape = (ident[2] // val.element_size(),)
        shape, stride, offset = tuple(val.shape), tuple(val.stride()), val.storage_offset()
        full_vector = (shape, stride, offset) == (storage_shape, (1,), 0)
        promoted = promoted_by_storage.get(ident)
        if promoted is None:
            source = val.detach()
            if not full_vector:
                source = source.as_strided(storage_shape, (1,), 0)
            promoted = source.to(dtype=fp32_dtype)
            promoted_by_storage[ident] = promoted
            state.promoted_call_count += 1
        return promoted if full_vector else promoted.as_strided(shape, stride, offset)

    return map_tree(
        _convert, tree, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=torch_mod)
    )


def _extract_tensor_leaves(obj: Any, torch_mod: Any | None) -> list[tuple[str, Any]]:
    if is_tensor_like(obj, torch_mod=torch_mod):
        return [("$", obj)]
    leaves, _ = flatten_tree_with_paths(
        obj, leaf_predicate=lambda item: is_tensor_like(item, torch_mod=torch_mod)
    )
    return [(path, val) for path, val in leaves if is_tensor_like(val, torch_mod=torch_mod)]


def _prepare_pair_for_compare(ref_t: Any, tgt_t: Any, torch_mod: Any) -> tuple[Any, Any]:
    ref_d = _dtype_short_name(ref_t.dtype)
    tgt_d = _dtype_short_name(tgt_t.dtype)
    fp32_dtype = getattr(torch_mod, "float32", "float32")
    if ref_d in _LOW_PREC_DTYPE_NAMES:
        ref_t = ref_t.detach().to(dtype=fp32_dtype)
        ref_d = "float32"
    if tgt_d in _LOW_PREC_DTYPE_NAMES:
        tgt_t = tgt_t.detach().to(dtype=fp32_dtype)
        tgt_d = "float32"
    view_as_real = getattr(torch_mod, "view_as_real", None)
    if callable(view_as_real):
        if ref_d.startswith("complex"):
            ref_t = view_as_real(ref_t.detach())
        if tgt_d.startswith("complex"):
            tgt_t = view_as_real(tgt_t.detach())
    return (ref_t, tgt_t)


def run_fp32_reference(
    fn: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    *,
    baseline_output: Any | None = None,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    memory_budget_bytes: int | None = None,
    max_multiplier: float = 2.0,
    available_hbm_bytes: int | None = None,
    raise_on_budget_exceeded: bool = True,
    raise_on_mixed_dtype_alias: bool = True,
    torch_mod: Any | None = None,
) -> Fp32ReferenceReport:
    """Run `fn(*args, **kwargs)` in a true-FP32 sandbox and compare against `baseline_output`.

    Enforces 2x HBM budget fail-fast BEFORE allocating any FP32 mirrors, guards `"torch_npu"`
    autocast, avoids global monkey-patching, and reports `partial_fp32_coverage` honestly when
    custom C++ / `torch_npu` ops execute.
    """
    t_mod = lazy_import_torch(torch_mod)
    kw = dict(kwargs) if kwargs is not None else {}
    call_tree: dict[str, Any] = {"args": args, "kwargs": kw}
    if callable(getattr(fn, "named_parameters", None)):
        call_tree["parameters"] = {str(n): p for n, p in fn.named_parameters()}
    if callable(getattr(fn, "named_buffers", None)):
        call_tree["buffers"] = {str(n): b for n, b in fn.named_buffers()}

    # Step 1: Fail-fast 2x memory budget + mixed-dtype storage alias check BEFORE any FP32 allocation.
    try:
        estimated_extra, effective_budget, within_budget = check_fp32_memory_budget(
            call_tree,
            memory_budget_bytes=memory_budget_bytes,
            max_multiplier=max_multiplier,
            available_hbm_bytes=available_hbm_bytes,
            raise_on_exceed=raise_on_budget_exceeded,
            torch_mod=t_mod,
        )
    except MixedDtypeStorageAliasError as exc:
        if raise_on_mixed_dtype_alias:
            raise
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="mixed_dtype_alias_error",
            numeric_issue="shape_or_dtype_mismatch",
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=0,
            memory_budget_bytes=memory_budget_bytes or 0,
            partial_fp32_coverage=False,
            uncovered_custom_ops=(),
            warnings=(str(exc),),
        )

    if not within_budget:
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="budget_exceeded",
            numeric_issue="none",
            max_abs_err=0.0,
            rel_l2_err=0.0,
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=estimated_extra,
            memory_budget_bytes=effective_budget,
            partial_fp32_coverage=False,
            uncovered_custom_ops=(),
            warnings=(
                f"fp32_memory_budget_exceeded: estimated {estimated_extra} B > budget {effective_budget} B",
            ),
        )

    # Step 2: Snapshot & promote FP32 inputs BEFORE baseline runs so in-place ops in fn(*args, **kw)
    # cannot contaminate the reference inputs.
    pre_state = Fp32SandboxState()
    try:
        fp32_args, fp32_kw = _promote_tree_to_fp32(
            (args, kw), pre_state, t_mod, isolate_copies=(baseline_output is None)
        )
    except MixedDtypeStorageAliasError as exc:
        if raise_on_mixed_dtype_alias:
            raise
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="mixed_dtype_alias_error",
            numeric_issue="shape_or_dtype_mismatch",
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=estimated_extra,
            memory_budget_bytes=effective_budget,
            partial_fp32_coverage=False,
            uncovered_custom_ops=(),
            warnings=(str(exc),),
        )

    # Step 3: Run baseline if not provided, then execute inside P0-guarded, Mode-based FP32 sandbox.
    target_out = baseline_output if baseline_output is not None else fn(*args, **kw)

    try:
        with fp32_reference_context(torch_mod=t_mod) as state:
            state.promoted_call_count += pre_state.promoted_call_count
            state.storage_real_dtype.update(pre_state.storage_real_dtype)
            ref_out = fn(*fp32_args, **fp32_kw)
    except MixedDtypeStorageAliasError as exc:
        if raise_on_mixed_dtype_alias:
            raise
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="mixed_dtype_alias_error",
            numeric_issue="shape_or_dtype_mismatch",
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=estimated_extra,
            memory_budget_bytes=effective_budget,
            partial_fp32_coverage=False,
            uncovered_custom_ops=(),
            warnings=(str(exc),),
        )

    uncovered = tuple(sorted(state.observed_custom_ops))
    partial = len(uncovered) > 0
    warnings = list(state.warnings)
    if partial:
        warnings.append(
            "partial_fp32_coverage: custom C++ / torch_npu extension ops executed outside pure "
            f"ATen FP32 dispatch ({', '.join(uncovered)}); reference accuracy is partial"
        )

    ref_leaves = _extract_tensor_leaves(ref_out, t_mod)
    tgt_leaves = _extract_tensor_leaves(target_out, t_mod)
    if not ref_leaves and not tgt_leaves:
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="ok",
            numeric_issue="none",
            max_abs_err=0.0,
            rel_l2_err=0.0,
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=estimated_extra,
            memory_budget_bytes=effective_budget,
            partial_fp32_coverage=partial,
            uncovered_custom_ops=uncovered,
            warnings=tuple(warnings),
        )
    if len(ref_leaves) != len(tgt_leaves) or [p for p, _ in ref_leaves] != [p for p, _ in tgt_leaves]:
        return Fp32ReferenceReport(
            schema="mindie-fp32-ref/2",
            status="diverged",
            numeric_issue="shape_or_dtype_mismatch",
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=None,
            ulp_max=0,
            estimated_extra_fp32_bytes=estimated_extra,
            memory_budget_bytes=effective_budget,
            partial_fp32_coverage=partial,
            uncovered_custom_ops=uncovered,
            warnings=tuple(warnings),
        )

    _ISSUE_RANK = {
        "none": 0,
        "value_diverged": 1,
        "shape_or_dtype_mismatch": 2,
        "target_inf": 3,
        "nonfinite_mismatch": 3,
        "inf": 3,
        "target_nan": 4,
        "nan": 4,
    }
    worst_issue = "none"
    max_abs = 0.0
    max_rel = 0.0
    min_cos: float | None = None
    max_ulp = 0
    for (_path, ref_t), (_, tgt_t) in zip(ref_leaves, tgt_leaves, strict=True):
        ref_cmp, tgt_cmp = _prepare_pair_for_compare(ref_t, tgt_t, t_mod)
        m = compare_tensors(ref_cmp, tgt_cmp, atol=atol, rtol=rtol, torch_mod=t_mod)
        if _ISSUE_RANK.get(m.numeric_issue, 1) > _ISSUE_RANK.get(worst_issue, 0):
            worst_issue = m.numeric_issue
        if m.max_abs_err > max_abs:
            max_abs = m.max_abs_err
        if m.rel_l2_err > max_rel:
            max_rel = m.rel_l2_err
        if m.cosine_sim is not None:
            min_cos = m.cosine_sim if min_cos is None else min(min_cos, m.cosine_sim)
        if m.ulp_max > max_ulp:
            max_ulp = m.ulp_max

    return Fp32ReferenceReport(
        schema="mindie-fp32-ref/2",
        status="ok" if worst_issue == "none" else "diverged",
        numeric_issue=worst_issue,  # type: ignore[arg-type]
        max_abs_err=max_abs,
        rel_l2_err=max_rel,
        cosine_sim=min_cos,
        ulp_max=max_ulp,
        estimated_extra_fp32_bytes=estimated_extra,
        memory_budget_bytes=effective_budget,
        partial_fp32_coverage=partial,
        uncovered_custom_ops=uncovered,
        warnings=tuple(warnings),
    )
