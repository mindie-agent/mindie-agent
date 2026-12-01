# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""LockstepDiffer, coarse-to-fine bisection, FakeQuantContract, and JitterAccumulator.

[Role] Cohesive precision divergence localization engine implementing inference-mode immutable
weight skipping (0 weight D2H), two-stage coarse-to-fine (`block -> leaf`) bisection,
non-overlapping `resolve_healing_frontier`, functional-call `FakeQuantContract`, and vectorized
O(1)-memory `JitterAccumulator` (integer/float/complex + homogeneous NaN/Inf zero-jitter).
[Invariants]
- Strictly zero top-level `torch` / `torch_npu` imports.
- `snapshot_parameters=False` by default in inference mode (`not is_grad_enabled()`): 0 D2H of
  immutable `nn.Parameter` weights.
- `resolve_healing_frontier` guarantees zero ancestor-descendant overlap in its output.
- `FakeQuantContract` uses `torch.func.functional_call` first (zero `_parameters`/`_buffers`
  mutation) and returns `status="unsupported"` when explicit quantization contract is absent.
- `JitterAccumulator` uses vectorized integer/float Welford updates (zero `.tolist()` loops).
- Compact `<32 KiB` serialized `LockstepReport`.
[Timeouts & Locks] Pure in-memory/device hook orchestration; no OS locks or subprocesses.
[Side-Effect Policy] Forward hooks are always removed inside `try/finally`; `heal=True` enforces
no-grad execution before replacing module outputs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fnmatch
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mindie_agent.debugger.api import LockstepModuleDiff, LockstepReport, UnusedSlotStatus
from mindie_agent.debugger.storage_graph import (
    DEFAULT_MAX_SNAPSHOT_BYTES,
    StorageGraph,
    UnsupportedTensorLayoutError,
    compare_tensors,
    flatten_tree_with_paths,
    is_tensor_like,
    lazy_import_torch,
    require_torch_tensor,
)

__all__ = (
    "MAX_REPORT_JSON_BYTES",
    "FakeQuantContract",
    "FakeQuantResult",
    "JitterAccumulator",
    "JitterSummary",
    "LockstepDiffer",
    "apply_fake_quant_weight",
    "resolve_healing_frontier",
    "run_with_fake_quant",
)

MAX_REPORT_JSON_BYTES = 32 * 1024
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)")
_BLOCK_PATH_RE = re.compile(r"^(?:[A-Za-z0-9_]+\.)*(?:layers|blocks|h)\.(\d+)$")


@dataclass(frozen=True, slots=True)
class LockstepComparisonReport(LockstepReport):
    """Lockstep comparison with the count of diffs excluded by the JSON budget."""

    omitted_diffs_count: int = 0


def _extract_layer_index(path: str) -> int | None:
    match = _LAYER_IDX_RE.search(path)
    if match is None:
        return None
    return int(match.group(1))


def _is_strict_ancestor(ancestor: str, descendant: str) -> bool:
    if ancestor == descendant:
        return False
    if ancestor == "":
        return descendant != ""
    return descendant.startswith(ancestor + ".")


def resolve_healing_frontier(
    module_paths: Sequence[str],
    *,
    include_patterns: Sequence[str] = (),
    layer_range: tuple[int, int] | None = None,
    mode: Literal["leaves", "roots"] = "leaves",
) -> tuple[str, ...]:
    """Resolve a deterministic module frontier with ZERO ancestor-descendant overlap.

    - Applies optional `include_patterns` (fnmatch) and `layer_range=(start, end)`.
    - In `mode="leaves"` (default), drops any path that is a strict ancestor of another kept path.
    - In `mode="roots"`, drops any path that has a strict ancestor already kept.
    """
    if layer_range is not None:
        start_layer, end_layer = layer_range
        if start_layer < 0 or end_layer < start_layer:
            raise ValueError(f"Invalid layer_range {layer_range}")

    seen: set[str] = set()
    filtered: list[str] = []
    for raw_path in module_paths:
        path = str(raw_path)
        if path in seen:
            continue
        if include_patterns and not any(fnmatch.fnmatch(path, pat) for pat in include_patterns):
            continue
        if layer_range is not None:
            layer_idx = _extract_layer_index(path)
            if layer_idx is None or not (layer_range[0] <= layer_idx < layer_range[1]):
                continue
        seen.add(path)
        filtered.append(path)

    if len(filtered) <= 1:
        return tuple(filtered)

    if mode == "leaves":
        kept: list[str] = []
        for candidate in filtered:
            if any(_is_strict_ancestor(candidate, other) for other in filtered):
                continue
            kept.append(candidate)
        return tuple(kept)

    if mode == "roots":
        kept = []
        for candidate in filtered:
            if any(_is_strict_ancestor(other, candidate) for other in filtered):
                continue
            kept.append(candidate)
        return tuple(kept)

    raise ValueError(f"Unsupported frontier mode: {mode!r}")


@dataclass(frozen=True, slots=True)
class JitterSummary:
    """O(1)-memory statistical summary emitted by `JitterAccumulator`."""

    count: int
    max_std: float
    max_range: float
    nonfinite_inconsistent_count: int
    is_complex: bool
    dtype_name: str


class _RealJitterState:
    """Internal vectorized Welford + min/max + homogeneous NaN/±Inf tracker."""

    def __init__(self, *, torch_mod: Any | None = None) -> None:
        self._torch_mod = torch_mod
        self.count = 0
        # Vectorized state grows with tensor size, not the number of observations.
        self._mean: Any = None
        self._m2: Any = None
        self._min: Any = None
        self._max: Any = None
        self._finite_count: Any = None
        self._first_nf_code: Any = None  # 0=finite, 1=NaN, 2=+Inf, 3=-Inf
        self._nf_inconsistent: Any = None

    def update(self, tensor: Any, t_mod: Any) -> None:
        flat_f64 = tensor.detach().to(device="cpu", dtype=t_mod.float64).reshape(-1)
        if self.count == 0:
            shape = flat_f64.shape
            self._mean = t_mod.zeros(shape, dtype=t_mod.float64)
            self._m2 = t_mod.zeros(shape, dtype=t_mod.float64)
            self._min = t_mod.full(shape, float("inf"), dtype=t_mod.float64)
            self._max = t_mod.full(shape, float("-inf"), dtype=t_mod.float64)
            self._finite_count = t_mod.zeros(shape, dtype=t_mod.int64)
            self._first_nf_code = t_mod.full(shape, -1, dtype=t_mod.int8)
            self._nf_inconsistent = t_mod.zeros(shape, dtype=t_mod.bool)

        is_nan = t_mod.isnan(flat_f64)
        is_posinf = t_mod.isposinf(flat_f64)
        is_neginf = t_mod.isneginf(flat_f64)
        is_fin = t_mod.isfinite(flat_f64)

        nf_code = t_mod.zeros_like(self._first_nf_code)
        nf_code = t_mod.where(is_nan, t_mod.full_like(nf_code, 1), nf_code)
        nf_code = t_mod.where(is_posinf, t_mod.full_like(nf_code, 2), nf_code)
        nf_code = t_mod.where(is_neginf, t_mod.full_like(nf_code, 3), nf_code)

        if self.count == 0:
            self._first_nf_code.copy_(nf_code)
        else:
            self._nf_inconsistent |= nf_code != self._first_nf_code

        # Vectorized Welford update on finite elements (handles int & float uniformly, 0 .tolist()).
        safe_x = t_mod.where(is_fin, flat_f64, self._mean)
        new_fc = self._finite_count + is_fin.to(dtype=t_mod.int64)
        denom = t_mod.where(new_fc > 0, new_fc.to(dtype=t_mod.float64), t_mod.ones_like(flat_f64))
        delta = safe_x - self._mean
        new_mean = t_mod.where(is_fin, self._mean + delta / denom, self._mean)
        delta2 = safe_x - new_mean
        new_m2 = t_mod.where(is_fin, self._m2 + delta * delta2, self._m2)

        self._mean = new_mean
        self._m2 = new_m2
        self._finite_count = new_fc
        self._min = t_mod.where(is_fin, t_mod.minimum(self._min, flat_f64), self._min)
        self._max = t_mod.where(is_fin, t_mod.maximum(self._max, flat_f64), self._max)
        self.count += 1

    def stats(self) -> tuple[float, float, int]:
        """Return `(max_std, max_range, nonfinite_inconsistent_count)`."""
        if self.count == 0:
            return (0.0, 0.0, 0)
        t_mod = lazy_import_torch(self._torch_mod)
        nf_inc = int(self._nf_inconsistent.sum().item())
        valid_var = self._finite_count >= 2
        if bool(valid_var.any().item()):
            denom = t_mod.where(
                valid_var,
                (self._finite_count - 1).to(dtype=t_mod.float64),
                t_mod.ones_like(self._m2),
            )
            std = t_mod.where(valid_var, t_mod.sqrt(t_mod.clamp(self._m2 / denom, min=0.0)), 0.0)
            max_std = float(std.max().item())
        else:
            max_std = 0.0
        has_fin = self._finite_count >= 1
        if bool(has_fin.any().item()):
            span = t_mod.where(has_fin, self._max - self._min, 0.0)
            max_range = float(span.max().item())
        else:
            max_range = 0.0
        return (max_std, max_range, nf_inc)


class JitterAccumulator:
    """O(1)-memory vectorized self-jitter accumulator (supports int, float, complex, homogeneous NaN/Inf)."""

    def __init__(self, *, torch_mod: Any | None = None) -> None:
        self._torch_mod = torch_mod
        self._real = _RealJitterState(torch_mod=torch_mod)
        self._imag: _RealJitterState | None = None
        self._is_complex = False
        self._dtype_name = ""
        self._shape: tuple[int, ...] | None = None

    @property
    def count(self) -> int:
        return self._real.count

    def reset(self) -> None:
        self._real = _RealJitterState(torch_mod=self._torch_mod)
        self._imag = None
        self._is_complex = False
        self._dtype_name = ""
        self._shape = None

    def update(self, tensor: Any) -> None:
        """Fold one observation into the online Welford / min-max / nonfinite tracker."""
        t_mod = lazy_import_torch(self._torch_mod)
        require_torch_tensor(tensor, t_mod)
        is_cplx = tensor.is_complex()
        shape = tuple(tensor.shape)
        if self._real.count == 0:
            self._is_complex = is_cplx
            self._dtype_name = str(tensor.dtype)
            self._shape = shape
            if is_cplx:
                self._imag = _RealJitterState(torch_mod=self._torch_mod)
        elif shape != self._shape or is_cplx != self._is_complex:
            raise ValueError("JitterAccumulator observation shape or tensor kind changed")

        if is_cplx:
            self._real.update(tensor.real, t_mod)
            assert self._imag is not None
            self._imag.update(tensor.imag, t_mod)
        else:
            self._real.update(tensor, t_mod)

    def summary(self) -> JitterSummary:
        r_std, r_rng, r_nf = self._real.stats()
        if self._imag is not None:
            i_std, i_rng, i_nf = self._imag.stats()
            return JitterSummary(
                count=self._real.count,
                max_std=max(r_std, i_std),
                max_range=max(r_rng, i_rng),
                nonfinite_inconsistent_count=r_nf + i_nf,
                is_complex=True,
                dtype_name=self._dtype_name,
            )
        return JitterSummary(
            count=self._real.count,
            max_std=r_std,
            max_range=r_rng,
            nonfinite_inconsistent_count=r_nf,
            is_complex=False,
            dtype_name=self._dtype_name,
        )

    def is_within_jitter(self, observed_max_abs_err: float, *, sigma_scale: float = 3.0) -> bool:
        """Return True if `observed_max_abs_err` falls within observed SJR noise floor."""
        if self.count < 3:
            return False
        s = self.summary()
        if s.nonfinite_inconsistent_count > 0:
            return False
        floor = max(s.max_range, sigma_scale * s.max_std)
        return observed_max_abs_err <= floor


@dataclass(frozen=True, slots=True)
class FakeQuantContract:
    """Explicit weight fake-quantization contract (never inferred by model name)."""

    module_path: str
    weight_bits: int
    quant_scheme: Literal["per_tensor", "per_channel", "per_group"]
    symmetric: bool = True
    group_size: int | None = None
    scale: Any | None = None
    zero_point: Any | None = None
    weight_param_name: str = "weight"


@dataclass(frozen=True, slots=True)
class FakeQuantResult:
    """Result of executing a module under an explicit `FakeQuantContract`."""

    status: Literal["ok", "unsupported", "error"]
    module_path: str
    used_functional_call: bool
    output: Any = None
    reason: str | None = None


def apply_fake_quant_weight(
    weight: Any,
    contract: FakeQuantContract,
    *,
    torch_mod: Any | None = None,
) -> Any:
    """Apply deterministic affine symmetric/asymmetric fake-quantization to `weight`."""
    bits = int(contract.weight_bits)
    if bits < 2 or bits > 16:
        raise ValueError(f"weight_bits must be in [2, 16], got {bits}")
    if contract.symmetric:
        qmin = -(1 << (bits - 1)) + 1
        qmax = (1 << (bits - 1)) - 1
    else:
        qmin = 0
        qmax = (1 << bits) - 1

    t_mod = lazy_import_torch(torch_mod)
    require_torch_tensor(weight, t_mod)
    wf = weight.detach().to(dtype=t_mod.float32)
    if contract.scale is not None:
        scale = contract.scale
        if not isinstance(scale, t_mod.Tensor):
            scale = t_mod.tensor(scale, dtype=t_mod.float32, device=wf.device)
        else:
            scale = scale.to(dtype=t_mod.float32, device=wf.device)
        scale = t_mod.clamp(scale, min=1e-12)
    elif contract.quant_scheme == "per_channel" and wf.ndim >= 1:
        reduce_dims = tuple(range(1, wf.ndim))
        amax = wf.abs().amax(dim=reduce_dims, keepdim=True) if reduce_dims else wf.abs()
        scale = t_mod.clamp(amax / float(qmax), min=1e-12)
    elif contract.quant_scheme == "per_group":
        gs = contract.group_size or 128
        orig_shape = wf.shape
        if wf.numel() % gs != 0:
            raise ValueError(
                f"per_group weight numel {wf.numel()} not divisible by group_size {gs}"
            )
        grouped = wf.reshape(-1, gs)
        amax = grouped.abs().amax(dim=1, keepdim=True)
        scale = t_mod.clamp(amax / float(qmax), min=1e-12)
        q = t_mod.clamp(t_mod.round(grouped / scale), qmin, qmax)
        return (q * scale).reshape(orig_shape).to(dtype=weight.dtype)
    else:
        amax = wf.abs().max()
        scale = t_mod.clamp(amax / float(qmax), min=1e-12)

    zp = 0.0 if contract.zero_point is None else contract.zero_point
    q = t_mod.clamp(t_mod.round(wf / scale + zp), qmin, qmax)
    return ((q - zp) * scale).to(dtype=weight.dtype)

def run_with_fake_quant(
    module: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any] | None = None,
    *,
    contract: FakeQuantContract | None = None,
    torch_mod: Any | None = None,
) -> FakeQuantResult:
    """Run a PyTorch module once with a stateless fake-quantized parameter override."""
    kw = dict(kwargs) if kwargs is not None else {}
    if contract is None:
        return FakeQuantResult(
            status="unsupported",
            module_path=getattr(module, "_mindie_path", "<unknown>"),
            used_functional_call=False,
            output=None,
            reason="missing_explicit_quant_contract",
        )

    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    func_call = getattr(getattr(t_mod, "func", None), "functional_call", None)
    module_type = getattr(getattr(t_mod, "nn", None), "Module", None)
    if not callable(func_call) or not isinstance(module_type, type) or not isinstance(module, module_type):
        return FakeQuantResult(
            status="unsupported",
            module_path=contract.module_path,
            used_functional_call=False,
            output=None,
            reason="functional_call_unavailable",
        )

    param_name = contract.weight_param_name
    try:
        orig_weight = module.get_parameter(param_name)
    except AttributeError:
        return FakeQuantResult(
            status="unsupported",
            module_path=contract.module_path,
            used_functional_call=False,
            output=None,
            reason=f"weight_parameter_missing:{param_name}",
        )
    try:
        fq_weight = apply_fake_quant_weight(orig_weight, contract, torch_mod=t_mod)
    except (ValueError, TypeError) as exc:
        return FakeQuantResult(
            status="error",
            module_path=contract.module_path,
            used_functional_call=False,
            output=None,
            reason=f"fake_quant_failed:{exc}",
        )

    out = func_call(module, {param_name: fq_weight}, args=args, kwargs=kw)
    return FakeQuantResult(
        status="ok",
        module_path=contract.module_path,
        used_functional_call=True,
        output=out,
        reason=None,
    )


def _is_grad_enabled(torch_mod: Any | None) -> bool:
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if t_mod is not None:
        fn = getattr(t_mod, "is_grad_enabled", None)
        if callable(fn):
            return bool(fn())
    return False


def _no_grad_context(torch_mod: Any | None) -> Any:
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    if t_mod is not None:
        ng = getattr(t_mod, "no_grad", None)
        if callable(ng):
            return ng()
    return contextlib.nullcontext()


def _is_parameter_obj(obj: Any, torch_mod: Any | None) -> bool:
    t_mod = torch_mod if torch_mod is not None else sys.modules.get("torch")
    param_cls = getattr(getattr(t_mod, "nn", None), "Parameter", None)
    return isinstance(param_cls, type) and isinstance(obj, param_cls)


def _extract_primary_tensor(output: Any, torch_mod: Any | None) -> Any | None:
    if is_tensor_like(output, torch_mod=torch_mod):
        return output
    leaves, _ = flatten_tree_with_paths(
        output, leaf_predicate=lambda obj: is_tensor_like(obj, torch_mod=torch_mod)
    )
    for _, val in leaves:
        if is_tensor_like(val, torch_mod=torch_mod):
            return val
    return None


def _check_unused_slot_status(tensor: Any, valid_length: int | None, torch_mod: Any | None) -> UnusedSlotStatus:
    if valid_length is None:
        return "not_applicable"
    t_mod = lazy_import_torch(torch_mod)
    flat = tensor.detach().reshape(-1)
    if valid_length >= flat.numel():
        return "not_applicable"
    tail = flat[valid_length:]
    if bool((~t_mod.isfinite(tail)).any().item()):
        return "nonfinite_pollution"
    if bool((tail != 0).any().item()):
        return "finite_dirty"
    return "clean_zero"


class LockstepDiffer:
    """Module-level lockstep numerical differ with inference weight skip & coarse-to-fine bisection."""

    def __init__(
        self,
        *,
        atol: float = 1e-3,
        rtol: float = 1e-2,
        snapshot_parameters: bool = False,
        heal: bool = True,
        heal_mode: Literal["storage", "reference_output"] = "storage",
        bisect_mode: Literal["coarse_to_fine", "leaf", "full"] = "coarse_to_fine",
        include_patterns: Sequence[str] = (),
        layer_range: tuple[int, int] | None = None,
        rank: int = 0,
        executed_remotely: bool = False,
        sjr_baseline_runs: int = 0,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        torch_mod: Any | None = None,
    ) -> None:
        if sjr_baseline_runs < 0:
            raise ValueError(f"sjr_baseline_runs must be >= 0, got {sjr_baseline_runs}")
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.snapshot_parameters = bool(snapshot_parameters)
        if heal_mode not in {"storage", "reference_output"}:
            raise ValueError(f"Unsupported lockstep heal_mode: {heal_mode!r}")
        self.heal = bool(heal)
        self.heal_mode = heal_mode
        self.bisect_mode = bisect_mode
        self.include_patterns = tuple(include_patterns)
        self.layer_range = layer_range
        self.rank = int(rank)
        self.executed_remotely = bool(executed_remotely)
        self.sjr_baseline_runs = int(sjr_baseline_runs)
        self.max_snapshot_bytes = int(max_snapshot_bytes)
        self._torch_mod = torch_mod
        self.parameter_snapshots_taken = 0
        self.parameter_snapshots_skipped = 0

    def should_snapshot_parameters(self) -> bool:
        """Return False in inference mode unless `snapshot_parameters=True` was explicitly requested."""
        return self.snapshot_parameters or _is_grad_enabled(self._torch_mod)

    def _named_modules_map(self, model: Any) -> dict[str, Any]:
        return {str(name): mod for name, mod in model.named_modules() if str(name) != ""}

    def _discover_block_frontier(self, all_paths: Sequence[str]) -> tuple[str, ...]:
        block_candidates = [p for p in all_paths if _BLOCK_PATH_RE.match(p)]
        if not block_candidates:
            # Fallback to shallowest top-level children when model does not use `layers.<N>` naming.
            return resolve_healing_frontier(
                all_paths,
                include_patterns=self.include_patterns,
                layer_range=self.layer_range,
                mode="roots",
            )
        return resolve_healing_frontier(
            block_candidates,
            include_patterns=self.include_patterns,
            layer_range=self.layer_range,
            mode="roots",
        )

    def _discover_leaf_frontier(
        self, all_paths: Sequence[str], *, under_prefix: str | None = None
    ) -> tuple[str, ...]:
        if under_prefix is not None:
            sub_paths = [p for p in all_paths if p.startswith(under_prefix + ".")]
            if not sub_paths:
                return (under_prefix,)
            return resolve_healing_frontier(sub_paths, mode="leaves")
        return resolve_healing_frontier(
            all_paths,
            include_patterns=self.include_patterns,
            layer_range=self.layer_range,
            mode="leaves",
        )

    def _record_parameter_snapshot_policy(self, model: Any) -> bool:
        """Audit parameter snapshot policy: skip immutable `nn.Parameter` in inference mode."""
        do_snap = self.should_snapshot_parameters()
        named_params_fn = getattr(model, "named_parameters", None)
        if not callable(named_params_fn):
            return do_snap
        if not do_snap:
            for _pname, _param in named_params_fn():
                self.parameter_snapshots_skipped += 1
            return False
        params_dict = {str(n): p for n, p in named_params_fn()}
        if params_dict:
            StorageGraph.capture(
                params_dict,
                capture_full_storage=False,
                max_snapshot_bytes=self.max_snapshot_bytes,
                torch_mod=self._torch_mod,
            )
            self.parameter_snapshots_taken += len(params_dict)
        return True

    def _capture_execution_trace(
        self,
        model: Any,
        run_fn: Callable[[Any], Any],
        frontier: tuple[str, ...],
        *,
        skip_params: bool,
    ) -> list[tuple[str, int, Any]]:
        modules_by_path = self._named_modules_map(model)
        ordinals: dict[str, int] = {}
        trace: list[tuple[str, int, Any]] = []
        handles: list[Any] = []

        def _make_hook(path: str) -> Callable[[Any, Any, Any], None]:
            def _hook(_mod: Any, _inputs: Any, output: Any) -> None:
                if skip_params and _is_parameter_obj(output, self._torch_mod):
                    self.parameter_snapshots_skipped += 1
                    return
                ord_idx = ordinals.get(path, 0)
                ordinals[path] = ord_idx + 1
                snap = StorageGraph.capture(
                    output,
                    capture_full_storage=False,
                    gap_merge_bytes=0,
                    max_snapshot_bytes=self.max_snapshot_bytes,
                    skip_predicate=(
                        (lambda _p, obj: _is_parameter_obj(obj, self._torch_mod))
                        if skip_params
                        else None
                    ),
                    torch_mod=self._torch_mod,
                )
                trace.append((path, ord_idx, (output, snap)))

            return _hook

        for path in frontier:
            mod = modules_by_path.get(path)
            if mod is not None and hasattr(mod, "register_forward_hook"):
                handles.append(mod.register_forward_hook(_make_hook(path)))

        try:
            run_fn(model)
        finally:
            for h in handles:
                h.remove()
        return trace

    def _run_lockstep_pass(
        self,
        ref_model: Any,
        tgt_model: Any,
        ref_run_fn: Callable[[Any], Any],
        tgt_run_fn: Callable[[Any], Any],
        frontier: tuple[str, ...],
        *,
        stage: Literal["block", "leaf", "full"],
        parameters_snapshotted: bool,
        valid_length: int | None = None,
    ) -> LockstepComparisonReport:
        """[Cohesive-Pipeline] Execute one aligned lockstep comparison/healing pass on `frontier`."""
        skip_params = not parameters_snapshotted

        # Optional >=3-run SJR baseline on reference model.
        sjr_accumulators: dict[tuple[str, int], JitterAccumulator] = {}
        if self.sjr_baseline_runs >= 3:
            for _ in range(self.sjr_baseline_runs):
                sjr_trace = self._capture_execution_trace(
                    ref_model, ref_run_fn, frontier, skip_params=skip_params
                )
                for path, ord_idx, (out_obj, _snap) in sjr_trace:
                    primary = _extract_primary_tensor(out_obj, self._torch_mod)
                    if primary is None:
                        continue
                    key = (path, ord_idx)
                    if key not in sjr_accumulators:
                        sjr_accumulators[key] = JitterAccumulator(torch_mod=self._torch_mod)
                    sjr_accumulators[key].update(primary)

        # Capture reference trace.
        ref_trace = self._capture_execution_trace(
            ref_model, ref_run_fn, frontier, skip_params=skip_params
        )

        # Run target under aligned lockstep hooks (heal=True enforces no_grad).
        tgt_modules = self._named_modules_map(tgt_model)
        tgt_ordinals: dict[str, int] = {}
        ref_cursor = 0
        diffs: list[LockstepModuleDiff] = []
        control_flow_diverged = False
        first_divergent_path: str | None = None
        handles: list[Any] = []

        class _ControlFlowStop(Exception):
            pass

        def _make_tgt_hook(path: str) -> Callable[[Any, Any, Any], Any]:
            def _hook(_mod: Any, _inputs: Any, output: Any) -> Any:
                nonlocal ref_cursor, control_flow_diverged, first_divergent_path
                ord_idx = tgt_ordinals.get(path, 0)
                tgt_ordinals[path] = ord_idx + 1

                if ref_cursor >= len(ref_trace):
                    control_flow_diverged = True
                    first_divergent_path = first_divergent_path or path
                    diffs.append(
                        LockstepModuleDiff(
                            canonical_path=path,
                            invocation_ordinal=ord_idx,
                            rank=self.rank,
                            healed=False,
                            status="control_flow_diverged",
                            numeric_issue="none",
                            max_abs_err=0.0,
                            rel_l2_err=0.0,
                            cosine_sim=None,
                            ulp_max=0,
                            nonfinite_mismatch_count=0,
                        )
                    )
                    raise _ControlFlowStop()

                exp_path, exp_ord, (ref_out, ref_snap) = ref_trace[ref_cursor]
                ref_cursor += 1
                if (path, ord_idx) != (exp_path, exp_ord):
                    control_flow_diverged = True
                    first_divergent_path = first_divergent_path or path
                    diffs.append(
                        LockstepModuleDiff(
                            canonical_path=path,
                            invocation_ordinal=ord_idx,
                            rank=self.rank,
                            healed=False,
                            status="control_flow_diverged",
                            numeric_issue="none",
                            max_abs_err=0.0,
                            rel_l2_err=0.0,
                            cosine_sim=None,
                            ulp_max=0,
                            nonfinite_mismatch_count=0,
                        )
                    )
                    raise _ControlFlowStop()

                ref_tensor = _extract_primary_tensor(ref_out, self._torch_mod)
                tgt_tensor = _extract_primary_tensor(output, self._torch_mod)
                if ref_tensor is None or tgt_tensor is None:
                    return None

                metrics = compare_tensors(
                    ref_tensor,
                    tgt_tensor,
                    atol=self.atol,
                    rtol=self.rtol,
                    torch_mod=self._torch_mod,
                )
                unused_status = _check_unused_slot_status(tgt_tensor, valid_length, self._torch_mod)
                issue = metrics.numeric_issue

                # Suppress false positives within verified >=3-run SJR noise floor.
                sjr = sjr_accumulators.get((path, ord_idx))
                if (
                    issue == "value_diverged"
                    and sjr is not None
                    and sjr.is_within_jitter(metrics.max_abs_err)
                ):
                    issue = "none"

                diverged = issue != "none"
                if diverged and first_divergent_path is None:
                    first_divergent_path = path

                healed = False
                replacement: Any = None
                if self.heal and diverged:
                    if _is_grad_enabled(self._torch_mod):
                        raise RuntimeError("lockstep_heal_requires_no_grad")
                    if self.heal_mode == "reference_output":
                        replacement = ref_out
                    else:
                        try:
                            StorageGraph.restore_in_place(ref_snap, output, torch_mod=self._torch_mod)
                        except (KeyError, ValueError, TypeError) as exc:
                            raise UnsupportedTensorLayoutError(
                                f"Storage restoration failed for {path!r} invocation {ord_idx}: {exc}",
                                code="lockstep_storage_restore_failed",
                            ) from exc
                    healed = True

                diffs.append(
                    LockstepModuleDiff(
                        canonical_path=path,
                        invocation_ordinal=ord_idx,
                        rank=self.rank,
                        healed=healed,
                        status="diverged" if diverged else "ok",
                        numeric_issue=issue,
                        max_abs_err=metrics.max_abs_err,
                        rel_l2_err=metrics.rel_l2_err,
                        cosine_sim=metrics.cosine_sim,
                        ulp_max=metrics.ulp_max,
                        nonfinite_mismatch_count=metrics.nonfinite_mismatch_count,
                        unused_slot_status=unused_status,
                    )
                )
                return replacement

            return _hook

        for path in frontier:
            mod = tgt_modules.get(path)
            if mod is not None and hasattr(mod, "register_forward_hook"):
                handles.append(mod.register_forward_hook(_make_tgt_hook(path)))

        ctx = _no_grad_context(self._torch_mod) if self.heal else contextlib.nullcontext()
        try:
            with ctx, contextlib.suppress(_ControlFlowStop):
                tgt_run_fn(tgt_model)
        finally:
            for h in handles:
                h.remove()

        if not control_flow_diverged and ref_cursor != len(ref_trace):
            control_flow_diverged = True
            missing_path, missing_ord, _ = ref_trace[ref_cursor]
            first_divergent_path = first_divergent_path or missing_path
            diffs.append(
                LockstepModuleDiff(
                    canonical_path=missing_path,
                    invocation_ordinal=missing_ord,
                    rank=self.rank,
                    healed=False,
                    status="control_flow_diverged",
                    numeric_issue="none",
                    max_abs_err=0.0,
                    rel_l2_err=0.0,
                    cosine_sim=None,
                    ulp_max=0,
                    nonfinite_mismatch_count=0,
                )
            )

        status: Literal["clean", "diverged", "control_flow_diverged"]
        if control_flow_diverged:
            status = "control_flow_diverged"
        elif first_divergent_path is not None:
            status = "diverged"
        else:
            status = "clean"

        return self._compact_report(
            LockstepComparisonReport(
                schema="mindie-lockstep/2",
                status=status,
                bisection_stage=stage,
                first_divergent_path=first_divergent_path,
                parameters_snapshotted=parameters_snapshotted,
                executed_remotely=self.executed_remotely,
                total_modules_compared=len(diffs),
                frontier_paths=frontier,
                module_diffs=tuple(diffs),
                sjr_baseline_runs=self.sjr_baseline_runs if self.sjr_baseline_runs >= 3 else 0,
            )
        )

    def _compact_report(self, report: LockstepComparisonReport) -> LockstepComparisonReport:
        """Budget the serialized report, keeping the earliest divergent entry first."""

        def json_size(value: Any) -> int:
            return len(json.dumps(value))

        if json_size(dataclasses.asdict(report)) <= MAX_REPORT_JSON_BYTES:
            return report
        priority = sorted(report.module_diffs, key=lambda diff: diff.status == "ok")
        empty = dataclasses.replace(
            report, frontier_paths=(), module_diffs=(), omitted_diffs_count=len(priority)
        )
        remaining = MAX_REPORT_JSON_BYTES - json_size(dataclasses.asdict(empty))
        if priority and priority[0].status != "ok" and json_size(dataclasses.asdict(priority[0])) > remaining:
            # A very long module name appears in both the report header and the first diff.
            path = priority[0].canonical_path[:1024] + "…"
            empty = dataclasses.replace(empty, first_divergent_path=path)
            priority[0] = dataclasses.replace(priority[0], canonical_path=path)
            remaining = MAX_REPORT_JSON_BYTES - json_size(dataclasses.asdict(empty))

        kept: list[LockstepModuleDiff] = []
        for diff in priority:
            size = json_size(dataclasses.asdict(diff)) + (2 if kept else 0)
            if size > remaining:
                break
            kept.append(diff)
            remaining -= size
        frontier: list[str] = []
        for path in report.frontier_paths:
            size = json_size(path) + (2 if frontier else 0)
            if size > remaining:
                break
            frontier.append(path)
            remaining -= size
        return dataclasses.replace(
            empty,
            frontier_paths=tuple(frontier),
            module_diffs=tuple(kept),
            omitted_diffs_count=len(priority) - len(kept),
        )

    def compare(
        self,
        ref_model: Any,
        tgt_model: Any,
        run_fn: Callable[[Any], Any],
        *,
        tgt_run_fn: Callable[[Any], Any] | None = None,
        valid_length: int | None = None,
    ) -> LockstepComparisonReport:
        """Compare `ref_model` and `tgt_model` with inference weight skip and coarse-to-fine bisection."""
        actual_tgt_run = tgt_run_fn if tgt_run_fn is not None else run_fn
        parameters_snapshotted = self._record_parameter_snapshot_policy(ref_model)

        ref_paths = list(self._named_modules_map(ref_model).keys())
        tgt_paths_set = set(self._named_modules_map(tgt_model).keys())
        common_paths = [p for p in ref_paths if p in tgt_paths_set]

        if self.bisect_mode == "coarse_to_fine":
            block_frontier = self._discover_block_frontier(common_paths)
            block_report = self._run_lockstep_pass(
                ref_model,
                tgt_model,
                run_fn,
                actual_tgt_run,
                block_frontier,
                stage="block",
                parameters_snapshotted=parameters_snapshotted,
                valid_length=valid_length,
            )
            if block_report.status != "diverged" or block_report.first_divergent_path is None:
                return block_report
            # Stage 2: expand ONLY the leaves inside the first divergent block!
            leaf_frontier = self._discover_leaf_frontier(
                common_paths, under_prefix=block_report.first_divergent_path
            )
            if leaf_frontier == (block_report.first_divergent_path,):
                return block_report
            leaf_report = self._run_lockstep_pass(
                ref_model,
                tgt_model,
                run_fn,
                actual_tgt_run,
                leaf_frontier,
                stage="leaf",
                parameters_snapshotted=parameters_snapshotted,
                valid_length=valid_length,
            )
            return leaf_report if leaf_report.status == "diverged" else block_report

        stage: Literal["block", "leaf", "full"] = "leaf" if self.bisect_mode == "leaf" else "full"
        frontier = self._discover_leaf_frontier(common_paths)
        return self._run_lockstep_pass(
            ref_model,
            tgt_model,
            run_fn,
            actual_tgt_run,
            frontier,
            stage=stage,
            parameters_snapshotted=parameters_snapshotted,
            valid_length=valid_length,
        )
