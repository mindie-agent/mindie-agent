# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Generic stateful recurrence/cache verification: 64-bit slots, sentinels, and speculative rollback."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from mindie_agent.contracts.kernel import UINT64_MAX, Verdict
from mindie_agent.kernel.target_kit.direct_elf_harness import (
    _check_poison_integrity,
    _clone_tensor_preserve_layout,
    _iter_tensors,
    _poison_tensor,
    _require_npu_runtime,
    _tensors_alias,
)

if TYPE_CHECKING:
    from mindie_agent.kernel.evaluate import StateSnapshot

_DTYPE_SPEC: dict[str, tuple[str, int]] = {
    "bf16": ("bfloat16", 2),
    "bfloat16": ("bfloat16", 2),
    "fp16": ("float16", 2),
    "float16": ("float16", 2),
    "fp32": ("float32", 4),
    "float32": ("float32", 4),
    "fp8": ("uint8", 1),
    "fp8_e4m3": ("uint8", 1),
    "float8_e4m3fn": ("uint8", 1),
    "int8": ("int8", 1),
    "uint8": ("uint8", 1),
    "int32": ("int32", 4),
    "int64": ("int64", 8),
}


@dataclass(frozen=True, slots=True)
class SlotBoundaryCheck:
    slot: int
    byte_offset: int
    last_byte_exclusive: int
    crosses_int32_bytes: bool
    crosses_int32_elements: bool
    in_bounds: bool


def verify_slot_addressing_64bit(
    slots: Sequence[int],
    *,
    stride_bytes: int,
    payload_bytes: int,
    allocation_bytes: int,
    element_bytes: int = 2,
    base_offset: int = 0,
) -> tuple[SlotBoundaryCheck, ...]:
    """Check widened 64-bit byte/element start offsets to expose signed-32 wrap and narrow store bugs."""
    if any(type(v) is not int or v < 0 for v in (stride_bytes, payload_bytes, allocation_bytes, element_bytes, base_offset)):
        raise ValueError("non-negative integer geometry required")
    if payload_bytes == 0 or element_bytes == 0:
        raise ValueError("positive payload_bytes and element_bytes required")
    results: list[SlotBoundaryCheck] = []
    int32_limit = 1 << 31
    for slot in slots:
        if type(slot) is not int or slot < 0:
            raise ValueError(f"invalid slot index {slot!r}")
        start = base_offset + slot * stride_bytes
        end = start + payload_bytes
        in_bounds = end <= allocation_bytes and end <= UINT64_MAX
        results.append(SlotBoundaryCheck(
            slot=slot,
            byte_offset=start,
            last_byte_exclusive=end,
            crosses_int32_bytes=start >= int32_limit,
            crosses_int32_elements=(start // element_bytes) >= int32_limit,
            in_bounds=in_bounds,
        ))
    return tuple(results)


@dataclass(frozen=True, slots=True)
class SpeculativeStepCase:
    """One forked speculative acceptance/rollback branch against identical initial snapshot."""

    accepted_drafts: int
    before: StateSnapshot
    expected_after: StateSnapshot
    observed_after: StateSnapshot
    expected_next_output: bytes
    observed_next_output: bytes


@dataclass(frozen=True, slots=True)
class StatefulParityReport:
    verdict: Verdict
    outcomes_checked: int
    failed_outcomes: tuple[int, ...]
    next_output_mismatches: tuple[int, ...]


def verify_speculative_state_outcomes(cases: Sequence[SpeculativeStepCase]) -> StatefulParityReport:
    """Verify state parity, untouched foreign sentinels, and next-step output across all accept outcomes."""
    from mindie_agent.kernel.evaluate import evaluate_state

    if not cases:
        raise ValueError("at least one speculative outcome case is required")
    failed: list[int] = []
    output_bad: list[int] = []
    for case in cases:
        if type(case.accepted_drafts) is not int or case.accepted_drafts < 0:
            raise ValueError("accepted_drafts must be a non-negative integer")
        state_verdict = evaluate_state(case.before, case.expected_after, case.observed_after)
        if state_verdict is not Verdict.PASS:
            failed.append(case.accepted_drafts)
        if case.observed_next_output != case.expected_next_output:
            output_bad.append(case.accepted_drafts)
    ok = not failed and not output_bad
    return StatefulParityReport(
        verdict=Verdict.PASS if ok else Verdict.FAIL,
        outcomes_checked=len(cases),
        failed_outcomes=tuple(failed),
        next_output_mismatches=tuple(output_bad),
    )


@dataclass(frozen=True, slots=True)
class NpuHighSlot64BitReport:
    """Live Ascend NPU high-slot 64-bit addressing and sentinel integrity verification receipt."""

    verdict: Verdict
    pool_shape: tuple[int, ...]
    dtype: str
    pool_bytes: int
    slot_stride_bytes: int
    low_slot: int
    high_slot: int
    high_slot_byte_offset: int
    crosses_int32_bytes: bool
    output_exact_match: bool
    state_exact_match: bool
    output_max_abs: float
    state_max_abs: float
    sentinels_checked: tuple[int, ...]
    corrupted_sentinels: tuple[int, ...]
    boundary_checks: tuple[SlotBoundaryCheck, ...]
    reason: str
    low_slot_mutated: bool = False
    high_slot_mutated: bool = False
    reference_checked: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _deterministic_slot_pattern(torch_mod: Any, shape: tuple[int, ...], tdtype: Any, seed_val: int) -> Any:
    """Create a deterministic, non-trivial NPU tensor pattern keyed by seed_val."""
    numel = math.prod(shape)
    base = torch_mod.arange(numel, device="npu", dtype=torch_mod.int64)
    if tdtype.is_floating_point:
        mixed = ((base * 1315423911 + (seed_val + 1) * 2654435761) & 0xFFFF).float()
        vals = (mixed / 32768.0 - 1.0) * (1.0 + 0.05 * (seed_val % 17))
        return vals.to(tdtype).reshape(shape)
    modulus = 127 if tdtype == torch_mod.int8 else 251
    vals = ((base + (seed_val + 1) * 37) % modulus).to(tdtype)
    return vals.reshape(shape)


def _compare_tensor_lists(
    ref_list: Sequence[Any],
    obs_list: Sequence[Any],
    torch_mod: Any,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> tuple[bool, bool, float]:
    """Compare two sequences of NPU tensors returning (exact_equal, allclose_ok, max_abs)."""
    if len(ref_list) != len(obs_list):
        return False, False, float("inf")
    if not ref_list:
        return True, True, 0.0
    exact = True
    close = True
    worst_abs = 0.0
    for a, b in zip(ref_list, obs_list, strict=True):
        if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
            return False, False, float("inf")
        if not torch_mod.equal(a, b):
            exact = False
        if a.is_floating_point():
            af = a.detach().float()
            bf = b.detach().float()
            if int((~torch_mod.isfinite(af)).sum().item()) > 0 or int((~torch_mod.isfinite(bf)).sum().item()) > 0:
                return False, False, float("nan")
            cur_abs = float((af - bf).abs().max().item()) if int(af.numel()) > 0 else 0.0
            worst_abs = max(worst_abs, cur_abs)
            if not torch_mod.allclose(af, bf, atol=atol, rtol=rtol):
                close = False
        else:
            cur_abs = float((a.to(torch_mod.int64) - b.to(torch_mod.int64)).abs().max().item()) if int(a.numel()) > 0 else 0.0
            worst_abs = max(worst_abs, cur_abs)
            if cur_abs > atol:
                close = False
    return exact, close, worst_abs


def _resolve_dtype_info(dtype: str | object) -> tuple[str, int | None]:
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key not in _DTYPE_SPEC:
            raise ValueError(f"unsupported dtype {dtype!r}; supported: {sorted(_DTYPE_SPEC)}")
        return key, _DTYPE_SPEC[key][1]
    return str(dtype).removeprefix("torch."), None


def run_npu_high_slot_64bit_test(
    step_fn: Callable[[Any, int], Any],
    *,
    slot_shape: Sequence[int],
    dtype: str | object,
    high_slot: int = 2048,
    low_slot: int = 3,
    sentinel_offsets: Sequence[int] = (-2, -1, 1, 2),
    pool_slots: int | None = None,
    atol: float = 0.0,
    reference_step_fn: Callable[[Any, int], Any] | None = None,
    require_output: bool = False,
) -> NpuHighSlot64BitReport:
    """Allocate a >2 GiB NPU pool whose high_slot starts >= 2^31 B and verify observable 64-bit writes."""
    shape = tuple(slot_shape)
    if not shape or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError(f"slot_shape must contain positive integers, got {slot_shape!r}")
    if type(low_slot) is not int or low_slot < 0:
        raise ValueError(f"low_slot must be a non-negative integer, got {low_slot!r}")
    if type(high_slot) is not int or high_slot <= low_slot:
        raise ValueError(f"high_slot ({high_slot!r}) must be an integer > low_slot ({low_slot!r})")
    if any(type(off) is not int or off == 0 for off in sentinel_offsets):
        raise ValueError("sentinel_offsets must contain non-zero integers")
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    if type(require_output) is not bool:
        raise ValueError("require_output must be a boolean")

    dtype_label, static_elem_bytes = _resolve_dtype_info(dtype)
    max_off = max((0, *sentinel_offsets))
    min_needed_slots = max(high_slot + max_off + 1, low_slot + max_off + 1)
    num_slots = min_needed_slots if pool_slots is None else pool_slots
    if type(num_slots) is not int or num_slots < min_needed_slots:
        raise ValueError(f"pool_slots ({num_slots!r}) must be >= {min_needed_slots}")

    slot_elems = math.prod(shape)
    int32_limit = 1 << 31
    if static_elem_bytes is not None:
        static_stride_bytes = slot_elems * static_elem_bytes
        if high_slot * static_stride_bytes < int32_limit:
            raise ValueError(
                f"high_slot={high_slot} with slot_shape={shape} and dtype={dtype_label!r} "
                f"(start byte {high_slot * static_stride_bytes}) does not cross 2^31 bytes ({int32_limit})"
            )

    torch_mod, _torch_npu = _require_npu_runtime()
    if isinstance(dtype, str):
        dtype_map: dict[str, tuple[Any, int]] = {
            "bf16": (torch_mod.bfloat16, 2),
            "bfloat16": (torch_mod.bfloat16, 2),
            "fp16": (torch_mod.float16, 2),
            "float16": (torch_mod.float16, 2),
            "fp32": (torch_mod.float32, 4),
            "float32": (torch_mod.float32, 4),
            "fp8": (torch_mod.uint8, 1),
            "fp8_e4m3": (torch_mod.uint8, 1),
            "float8_e4m3fn": (torch_mod.uint8, 1),
            "int8": (torch_mod.int8, 1),
            "uint8": (torch_mod.uint8, 1),
            "int32": (torch_mod.int32, 4),
            "int64": (torch_mod.int64, 8),
        }
        tdtype, elem_bytes = dtype_map[dtype_label]
    else:
        tdtype = dtype
        probe_t = torch_mod.empty(1, dtype=tdtype)
        elem_bytes = int(probe_t.element_size())
        del probe_t

    slot_stride_bytes = slot_elems * elem_bytes
    allocation_bytes = num_slots * slot_stride_bytes
    if high_slot * slot_stride_bytes < int32_limit:
        raise ValueError(
            f"high_slot={high_slot} start byte {high_slot * slot_stride_bytes} does not cross 2^31 bytes"
        )

    sentinel_set: set[int] = set()
    for base_slot in (low_slot, high_slot):
        for off in sentinel_offsets:
            cand_s = base_slot + off
            if 0 <= cand_s < num_slots and cand_s not in (low_slot, high_slot):
                sentinel_set.add(cand_s)
    # Include slot 0 to catch signed-32 wrap-around targeting pool base.
    if 0 not in (low_slot, high_slot):
        sentinel_set.add(0)
    sentinels = tuple(sorted(sentinel_set))

    boundary_checks = verify_slot_addressing_64bit(
        (low_slot, high_slot, *sentinels),
        stride_bytes=slot_stride_bytes,
        payload_bytes=slot_stride_bytes,
        allocation_bytes=allocation_bytes,
        element_bytes=elem_bytes,
    )
    high_check = boundary_checks[1]

    pool: Any = None
    saved_sentinels: dict[int, Any] = {}
    try:
        pool = torch_mod.zeros((num_slots, *shape), device="npu", dtype=tdtype)
        init_state = _deterministic_slot_pattern(torch_mod, shape, tdtype, seed_val=42)
        pool[low_slot].copy_(init_state)
        pool[high_slot].copy_(init_state)

        for s_idx in sentinels:
            pat = _deterministic_slot_pattern(torch_mod, shape, tdtype, seed_val=10_000 + s_idx)
            pool[s_idx].copy_(pat)
            saved_sentinels[s_idx] = pat
        torch_mod.npu.synchronize()

        ref_checked = False
        ref_state: Any = None
        ref_out: list[Any] = []
        ref_mutated = True
        if reference_step_fn is not None:
            ref_checked = True
            ref_pool = init_state.unsqueeze(0).clone()
            ref_out_raw = reference_step_fn(ref_pool, 0)
            torch_mod.npu.synchronize()
            ref_state = ref_pool[0].clone()
            ref_out = [_clone_tensor_preserve_layout(t, torch_mod) for t in _iter_tensors(ref_out_raw, torch_mod)]
            ref_mutated = not torch_mod.equal(ref_state, init_state)
            del ref_pool

        out_low_raw = step_fn(pool, low_slot)
        torch_mod.npu.synchronize()
        out_low = [_clone_tensor_preserve_layout(t, torch_mod) for t in _iter_tensors(out_low_raw, torch_mod)]

        out_high_raw = step_fn(pool, high_slot)
        torch_mod.npu.synchronize()
        out_high = [_clone_tensor_preserve_layout(t, torch_mod) for t in _iter_tensors(out_high_raw, torch_mod)]

        low_mutated = not torch_mod.equal(pool[low_slot], init_state)
        high_mutated = not torch_mod.equal(pool[high_slot], init_state)

        out_exact, out_close, out_max_abs = _compare_tensor_lists(out_low, out_high, torch_mod, atol=atol, rtol=0.0)
        st_exact, st_close, st_max_abs = _compare_tensor_lists(
            (pool[low_slot],), (pool[high_slot],), torch_mod, atol=atol, rtol=0.0,
        )

        ref_reasons: list[str] = []
        if ref_checked:
            if not ref_mutated:
                ref_reasons.append("reference_step_fn produced no observable state transition")
            r_low_exact, r_low_close, r_low_abs = _compare_tensor_lists(
                (ref_state,), (pool[low_slot],), torch_mod, atol=atol, rtol=0.0,
            )
            r_hi_exact, r_hi_close, r_hi_abs = _compare_tensor_lists(
                (ref_state,), (pool[high_slot],), torch_mod, atol=atol, rtol=0.0,
            )
            st_exact = st_exact and r_low_exact and r_hi_exact
            st_close = st_close and r_low_close and r_hi_close
            st_max_abs = max(st_max_abs, r_low_abs, r_hi_abs) if all(
                math.isfinite(v) for v in (st_max_abs, r_low_abs, r_hi_abs)
            ) else float("nan")
            if not (r_low_exact if atol == 0.0 else r_low_close):
                ref_reasons.append(f"low_slot state diverged from reference transition (max_abs={r_low_abs:.6g})")
            if not (r_hi_exact if atol == 0.0 else r_hi_close):
                ref_reasons.append(f"high_slot state diverged from reference transition (max_abs={r_hi_abs:.6g})")
            if ref_out or out_low or out_high:
                ro_low_exact, ro_low_close, ro_low_abs = _compare_tensor_lists(
                    ref_out, out_low, torch_mod, atol=atol, rtol=0.0,
                )
                ro_hi_exact, ro_hi_close, ro_hi_abs = _compare_tensor_lists(
                    ref_out, out_high, torch_mod, atol=atol, rtol=0.0,
                )
                out_exact = out_exact and ro_low_exact and ro_hi_exact
                out_close = out_close and ro_low_close and ro_hi_close
                out_max_abs = max(out_max_abs, ro_low_abs, ro_hi_abs) if all(
                    math.isfinite(v) for v in (out_max_abs, ro_low_abs, ro_hi_abs)
                ) else float("nan")
                if not (ro_low_exact if atol == 0.0 else ro_low_close):
                    ref_reasons.append(f"low_slot output diverged from reference (max_abs={ro_low_abs:.6g})")
                if not (ro_hi_exact if atol == 0.0 else ro_hi_close):
                    ref_reasons.append(f"high_slot output diverged from reference (max_abs={ro_hi_abs:.6g})")

        corrupted: list[int] = []
        for s_idx in sentinels:
            if not torch_mod.equal(pool[s_idx], saved_sentinels[s_idx]):
                corrupted.append(s_idx)

        reasons: list[str] = []
        if not high_check.crosses_int32_bytes:
            reasons.append("high_slot start address did not reach 2^31 byte boundary")
        if not low_mutated:
            reasons.append("low_slot state was not modified (no-op kernel detected)")
        if not high_mutated:
            reasons.append("high_slot state was not modified (no-op or 64-bit addressing miss detected)")
        if require_output and (not out_low or not out_high):
            reasons.append("require_output=True but step_fn returned empty output tensor list")
        out_ok = out_exact if atol == 0.0 else out_close
        st_ok = st_exact if atol == 0.0 else st_close
        if not out_ok:
            reasons.append(f"high_slot vs low_slot output mismatch (max_abs={out_max_abs:.6g})")
        if not st_ok:
            reasons.append(f"high_slot vs low_slot state mismatch (max_abs={st_max_abs:.6g})")
        reasons.extend(ref_reasons)
        if corrupted:
            reasons.append(f"corrupted sentinel slot(s): {corrupted}")

        return NpuHighSlot64BitReport(
            verdict=Verdict.PASS if not reasons else Verdict.FAIL,
            pool_shape=(num_slots, *shape),
            dtype=dtype_label,
            pool_bytes=allocation_bytes,
            slot_stride_bytes=slot_stride_bytes,
            low_slot=low_slot,
            high_slot=high_slot,
            high_slot_byte_offset=high_check.byte_offset,
            crosses_int32_bytes=high_check.crosses_int32_bytes,
            output_exact_match=out_exact,
            state_exact_match=st_exact,
            output_max_abs=out_max_abs,
            state_max_abs=st_max_abs,
            sentinels_checked=sentinels,
            corrupted_sentinels=tuple(corrupted),
            boundary_checks=boundary_checks,
            reason="; ".join(reasons) if reasons else "high-slot 64-bit observable write and sentinel integrity verified",
            low_slot_mutated=low_mutated,
            high_slot_mutated=high_mutated,
            reference_checked=ref_checked,
        )
    finally:
        saved_sentinels.clear()
        del pool
        torch_mod.npu.empty_cache()


@dataclass(frozen=True, slots=True)
class NpuStatefulForkReport:
    """Live Ascend NPU speculative-accept fork parity and 2-step multi-branch NPUGraph replay receipt."""

    verdict: Verdict
    outcomes_checked: tuple[int, ...]
    failed_step1_output: tuple[int, ...]
    failed_step1_state: tuple[int, ...]
    failed_step2_output: tuple[int, ...]
    failed_step2_state: tuple[int, ...]
    max_step1_output_abs: float
    max_step1_state_abs: float
    max_step2_output_abs: float
    max_step2_state_abs: float
    graph_replay_checked: bool
    graph_replay_count: int
    graph_replay_deterministic: bool
    graph_replay_vs_eager_ok: bool
    reason: str
    graph_outcomes_checked: tuple[int, ...] = ()
    failed_graph_outcomes: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _step_arity(fn: Callable[..., Any]) -> int:
    """Inspect callable positional parameter count without relying on TypeError retries."""
    sig = inspect.signature(fn)
    positional = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return 3
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    if positional >= 3:
        return 3
    if positional == 2:
        return 2
    raise TypeError(f"step_fn must accept (state, accepted_drafts) or (state, accepted_drafts, step_idx); got {sig}")


def _invoke_state_step(fn: Callable[..., Any], arity: int, state: Any, accept: int, step_idx: int) -> Any:
    if arity >= 3:
        return fn(state, accept, step_idx)
    return fn(state, accept)


def _run_two_step_graph_branch(
    torch_mod: Any,
    candidate_step_fn: Callable[..., Any],
    cand_arity: int,
    snap_a: Any,
    snap_b: Any,
    accept: int,
    next_accept: int,
    *,
    replay_count: int,
    atol: float,
    rtol: float,
) -> tuple[bool, bool, str | None]:
    """Capture and verify two consecutive NPUGraph steps (step 0 & step 1) with alias-safe output poisoning."""
    eager_a_st = _clone_tensor_preserve_layout(snap_a, torch_mod)
    eager_a_out1 = [
        _clone_tensor_preserve_layout(t, torch_mod)
        for t in _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, eager_a_st, accept, 0), torch_mod)
    ]
    eager_a_st1 = _clone_tensor_preserve_layout(eager_a_st, torch_mod)
    eager_a_out2 = [
        _clone_tensor_preserve_layout(t, torch_mod)
        for t in _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, eager_a_st, next_accept, 1), torch_mod)
    ]
    eager_a_st2 = _clone_tensor_preserve_layout(eager_a_st, torch_mod)

    eager_b_st = _clone_tensor_preserve_layout(snap_b, torch_mod)
    eager_b_out1 = [
        _clone_tensor_preserve_layout(t, torch_mod)
        for t in _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, eager_b_st, accept, 0), torch_mod)
    ]
    eager_b_st1 = _clone_tensor_preserve_layout(eager_b_st, torch_mod)
    eager_b_out2 = [
        _clone_tensor_preserve_layout(t, torch_mod)
        for t in _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, eager_b_st, next_accept, 1), torch_mod)
    ]
    eager_b_st2 = _clone_tensor_preserve_layout(eager_b_st, torch_mod)
    torch_mod.npu.synchronize()

    fixed_state = _clone_tensor_preserve_layout(snap_a, torch_mod)
    stream = torch_mod.npu.Stream()
    with torch_mod.npu.stream(stream):
        for _ in range(3):
            fixed_state.copy_(snap_a)
            _invoke_state_step(candidate_step_fn, cand_arity, fixed_state, accept, 0)
            _invoke_state_step(candidate_step_fn, cand_arity, fixed_state, next_accept, 1)
    stream.synchronize()

    fixed_state.copy_(snap_a)
    torch_mod.npu.synchronize()
    graph_step1 = torch_mod.npu.NPUGraph()
    with torch_mod.npu.graph(graph_step1, stream=stream):
        g1_ret = _invoke_state_step(candidate_step_fn, cand_arity, fixed_state, accept, 0)
    torch_mod.npu.synchronize()
    g1_outs = _iter_tensors(g1_ret, torch_mod)

    graph_step2 = torch_mod.npu.NPUGraph()
    with torch_mod.npu.graph(graph_step2, stream=stream):
        g2_ret = _invoke_state_step(candidate_step_fn, cand_arity, fixed_state, next_accept, 1)
    torch_mod.npu.synchronize()
    g2_outs = _iter_tensors(g2_ret, torch_mod)

    # Alias-safe disjoint poisoning: never poison outputs that alias fixed_state.
    g1_poisonable_idx = tuple(i for i, out_t in enumerate(g1_outs) if not _tensors_alias(out_t, fixed_state))
    g2_poisonable_idx = tuple(i for i, out_t in enumerate(g2_outs) if not _tensors_alias(out_t, fixed_state))

    det_ok = True
    vs_eager_ok = True
    first_err: str | None = None

    first_a: tuple[list[Any], Any, list[Any], Any] | None = None
    first_b: tuple[list[Any], Any, list[Any], Any] | None = None

    try:
        for step in range(replay_count):
            is_a = (step % 2) == 0
            fixed_state.copy_(snap_a if is_a else snap_b)
            for idx_p in g1_poisonable_idx:
                _poison_tensor(g1_outs[idx_p], torch_mod)
            torch_mod.npu.synchronize()
            graph_step1.replay()
            torch_mod.npu.synchronize()

            obs_out1 = [_clone_tensor_preserve_layout(t, torch_mod) for t in g1_outs]
            obs_st1 = _clone_tensor_preserve_layout(fixed_state, torch_mod)

            for idx_p in g2_poisonable_idx:
                _poison_tensor(g2_outs[idx_p], torch_mod)
            torch_mod.npu.synchronize()
            graph_step2.replay()
            torch_mod.npu.synchronize()

            obs_out2 = [_clone_tensor_preserve_layout(t, torch_mod) for t in g2_outs]
            obs_st2 = _clone_tensor_preserve_layout(fixed_state, torch_mod)

            ref_o1 = eager_a_out1 if is_a else eager_b_out1
            ref_s1 = eager_a_st1 if is_a else eager_b_st1
            ref_o2 = eager_a_out2 if is_a else eager_b_out2
            ref_s2 = eager_a_st2 if is_a else eager_b_st2

            if g1_poisonable_idx:
                p1_ok, _, p1_msg = _check_poison_integrity(
                    [obs_out1[i] for i in g1_poisonable_idx],
                    [ref_o1[i] for i in g1_poisonable_idx] if len(ref_o1) == len(obs_out1) else None,
                    torch_mod,
                    check_integer_sentinels=True,
                )
                if not p1_ok:
                    vs_eager_ok = False
                    first_err = first_err or f"accept={accept} step-1 graph poison failed: {p1_msg}"
            if g2_poisonable_idx:
                p2_ok, _, p2_msg = _check_poison_integrity(
                    [obs_out2[i] for i in g2_poisonable_idx],
                    [ref_o2[i] for i in g2_poisonable_idx] if len(ref_o2) == len(obs_out2) else None,
                    torch_mod,
                    check_integer_sentinels=True,
                )
                if not p2_ok:
                    vs_eager_ok = False
                    first_err = first_err or f"accept={accept} step-2 graph poison failed: {p2_msg}"

            if is_a:
                if first_a is None:
                    first_a = (obs_out1, obs_st1, obs_out2, obs_st2)
                elif (
                    not torch_mod.equal(first_a[1], obs_st1)
                    or not torch_mod.equal(first_a[3], obs_st2)
                    or any(not torch_mod.equal(x, y) for x, y in zip(first_a[0], obs_out1, strict=True))
                    or any(not torch_mod.equal(x, y) for x, y in zip(first_a[2], obs_out2, strict=True))
                ):
                    det_ok = False
            else:
                if first_b is None:
                    first_b = (obs_out1, obs_st1, obs_out2, obs_st2)
                elif (
                    not torch_mod.equal(first_b[1], obs_st1)
                    or not torch_mod.equal(first_b[3], obs_st2)
                    or any(not torch_mod.equal(x, y) for x, y in zip(first_b[0], obs_out1, strict=True))
                    or any(not torch_mod.equal(x, y) for x, y in zip(first_b[2], obs_out2, strict=True))
                ):
                    det_ok = False

            _, ok_go1, err_o1 = _compare_tensor_lists(ref_o1, obs_out1, torch_mod, atol=atol, rtol=rtol)
            _, ok_gs1, err_s1 = _compare_tensor_lists((ref_s1,), (obs_st1,), torch_mod, atol=atol, rtol=rtol)
            _, ok_go2, err_o2 = _compare_tensor_lists(ref_o2, obs_out2, torch_mod, atol=atol, rtol=rtol)
            _, ok_gs2, err_s2 = _compare_tensor_lists((ref_s2,), (obs_st2,), torch_mod, atol=atol, rtol=rtol)
            if not (ok_go1 and ok_gs1 and ok_go2 and ok_gs2):
                vs_eager_ok = False
                first_err = first_err or (
                    f"accept={accept} graph replay diverged from eager "
                    f"(s1_out={err_o1:.6g}, s1_st={err_s1:.6g}, s2_out={err_o2:.6g}, s2_st={err_s2:.6g})"
                )
    finally:
        del graph_step1, graph_step2
    return det_ok, vs_eager_ok, first_err


def run_npu_stateful_fork_test(
    baseline_step_fn: Callable[..., Any],
    candidate_step_fn: Callable[..., Any],
    initial_state_tensor: Any,
    accept_outcomes: Sequence[int] = (0, 1, 2, 3),
    *,
    replay_count: int = 10,
    use_npu_graph: bool = True,
    atol: float = 1e-3,
    rtol: float = 1e-3,
    step2_accept: int | None = None,
) -> NpuStatefulForkReport:
    """Fork baseline and candidate from identical NPU snapshots across all outcomes + 2-step NPUGraph replays."""
    outcomes = tuple(accept_outcomes)
    if not outcomes or any(type(a) is not int or a < 0 for a in outcomes):
        raise ValueError("accept_outcomes must be a non-empty sequence of non-negative integers")
    if type(replay_count) is not int or replay_count < 2:
        raise ValueError(f"replay_count must be an integer >= 2, got {replay_count!r}")
    if not math.isfinite(atol) or atol < 0 or not math.isfinite(rtol) or rtol < 0:
        raise ValueError("atol and rtol must be finite and non-negative")
    if step2_accept is not None and (type(step2_accept) is not int or step2_accept < 0):
        raise ValueError(f"step2_accept must be a non-negative integer, got {step2_accept!r}")

    base_arity = _step_arity(baseline_step_fn)
    cand_arity = _step_arity(candidate_step_fn)

    torch_mod, _torch_npu = _require_npu_runtime()
    if not isinstance(initial_state_tensor, torch_mod.Tensor):
        raise TypeError("initial_state_tensor must be a torch.Tensor")
    init_npu = _clone_tensor_preserve_layout(initial_state_tensor.detach().to("npu"), torch_mod)
    torch_mod.npu.synchronize()

    failed_s1_out: list[int] = []
    failed_s1_st: list[int] = []
    failed_s2_out: list[int] = []
    failed_s2_st: list[int] = []
    max_s1_out = 0.0
    max_s1_st = 0.0
    max_s2_out = 0.0
    max_s2_st = 0.0
    next_accept = outcomes[0] if step2_accept is None else step2_accept

    for accept in outcomes:
        base_state = _clone_tensor_preserve_layout(init_npu, torch_mod)
        cand_state = _clone_tensor_preserve_layout(init_npu, torch_mod)

        base_out1 = _iter_tensors(_invoke_state_step(baseline_step_fn, base_arity, base_state, accept, 0), torch_mod)
        cand_out1 = _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, cand_state, accept, 0), torch_mod)
        torch_mod.npu.synchronize()

        _, ok_o1, err_o1 = _compare_tensor_lists(base_out1, cand_out1, torch_mod, atol=atol, rtol=rtol)
        _, ok_s1, err_s1 = _compare_tensor_lists((base_state,), (cand_state,), torch_mod, atol=atol, rtol=rtol)
        max_s1_out = max(max_s1_out, err_o1) if math.isfinite(err_o1) else float("nan")
        max_s1_st = max(max_s1_st, err_s1) if math.isfinite(err_s1) else float("nan")
        if not ok_o1:
            failed_s1_out.append(accept)
        if not ok_s1:
            failed_s1_st.append(accept)

        base_out2 = _iter_tensors(_invoke_state_step(baseline_step_fn, base_arity, base_state, next_accept, 1), torch_mod)
        cand_out2 = _iter_tensors(_invoke_state_step(candidate_step_fn, cand_arity, cand_state, next_accept, 1), torch_mod)
        torch_mod.npu.synchronize()

        _, ok_o2, err_o2 = _compare_tensor_lists(base_out2, cand_out2, torch_mod, atol=atol, rtol=rtol)
        _, ok_s2, err_s2 = _compare_tensor_lists((base_state,), (cand_state,), torch_mod, atol=atol, rtol=rtol)
        max_s2_out = max(max_s2_out, err_o2) if math.isfinite(err_o2) else float("nan")
        max_s2_st = max(max_s2_st, err_s2) if math.isfinite(err_s2) else float("nan")
        if not ok_o2:
            failed_s2_out.append(accept)
        if not ok_s2:
            failed_s2_st.append(accept)

    graph_checked = False
    graph_det = True
    graph_vs_eager = True
    graph_outcomes: list[int] = []
    failed_graph_outcomes: list[int] = []
    graph_errors: list[str] = []

    if use_npu_graph:
        graph_checked = True
        snap_a = _clone_tensor_preserve_layout(init_npu, torch_mod)
        snap_b = _clone_tensor_preserve_layout(init_npu, torch_mod)
        with torch_mod.no_grad():
            if snap_b.is_floating_point():
                snap_b.mul_(0.5).add_(0.25)
            elif snap_b.dtype == torch_mod.bool:
                snap_b.logical_not_()
            else:
                snap_b.bitwise_xor_(1)

        for accept in outcomes:
            graph_outcomes.append(accept)
            b_det, b_evg, b_err = _run_two_step_graph_branch(
                torch_mod,
                candidate_step_fn,
                cand_arity,
                snap_a,
                snap_b,
                accept,
                next_accept,
                replay_count=replay_count,
                atol=atol,
                rtol=rtol,
            )
            if not b_det:
                graph_det = False
            if not b_evg:
                graph_vs_eager = False
            if not b_det or not b_evg:
                failed_graph_outcomes.append(accept)
                if b_err:
                    graph_errors.append(b_err)

    reasons: list[str] = []
    if failed_s1_out:
        reasons.append(f"step-1 output parity failed for accept={failed_s1_out}")
    if failed_s1_st:
        reasons.append(f"step-1 state parity failed for accept={failed_s1_st}")
    if failed_s2_out:
        reasons.append(f"step-2 output parity failed for accept={failed_s2_out}")
    if failed_s2_st:
        reasons.append(f"step-2 state parity failed for accept={failed_s2_st}")
    if graph_checked and not graph_det:
        reasons.append(f"NPUGraph {replay_count}x 2-step replay was non-deterministic for accept={failed_graph_outcomes}")
    if graph_checked and not graph_vs_eager:
        reasons.append(
            "; ".join(graph_errors) if graph_errors else "NPUGraph 2-step replay diverged from eager step execution"
        )

    return NpuStatefulForkReport(
        verdict=Verdict.PASS if not reasons else Verdict.FAIL,
        outcomes_checked=outcomes,
        failed_step1_output=tuple(failed_s1_out),
        failed_step1_state=tuple(failed_s1_st),
        failed_step2_output=tuple(failed_s2_out),
        failed_step2_state=tuple(failed_s2_st),
        max_step1_output_abs=max_s1_out,
        max_step1_state_abs=max_s1_st,
        max_step2_output_abs=max_s2_out,
        max_step2_state_abs=max_s2_st,
        graph_replay_checked=graph_checked,
        graph_replay_count=replay_count if graph_checked else 0,
        graph_replay_deterministic=graph_det,
        graph_replay_vs_eager_ok=graph_vs_eager,
        reason="; ".join(reasons) if reasons else "all speculative fork outcomes and 2-step NPUGraph replays passed",
        graph_outcomes_checked=tuple(graph_outcomes),
        failed_graph_outcomes=tuple(failed_graph_outcomes),
    )
