# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-Python AISS-style SRAM, synchronization, and Split-K tile solver (`mindie kernel tile-solve`).

[Role] Enumerate, verify, and deterministically rank feasible tile schedules for Ascend NPU
  dense GEMM kernels purely offline from the canonical SKU hardware SSOT (`contracts/kernel.py`).
[Invariants]
  - Isolated pure-Python engine: imports ONLY stdlib, `contracts/kernel.py`, and `kernel/api.py`
    (zero `sim`, zero `torch`/`torch_npu`, zero SDK/device probes).
  - Never conflates Attention Split-KV with GEMM Split-K (`op_kind != 'dense_gemm'` returns
    `SolveStatus.UNSUPPORTED` cleanly).
  - Verifies 64-bit addressing via `byte_range` and rounds packed low-bit rows up along the
    packing axis BEFORE scale and padding accounting.
  - Constructs real half-open `[first, release)` liveness intervals for every buffer across
    `L1`, `L0A`, `L0B`, `L0C`, and `UB` and verifies every `Peak.fits` via `check_capacity`.
  - Verifies synchronization pool availability, cross-core vs intra-core separation, closed
    producer/consumer loops, cross-iteration reuse, and head/tail drain via `check_sync` +
    `verify_sync_lifecycle`.
  - Enforces `SplitKReductionSpec.within_budget`, workspace bounds, and launch budgets.
  - Preserves diverse dataflow representatives in Top-K and exposes a post-compile actual
    resource cross-check hook.
[Timeouts & Locks] Deterministic bounded CPU search (< 1s for standard grids).
[Side-Effect Policy] Strictly read-only unless `write_candidate_resource_plans` is called.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal, TypeAlias, cast

from mindie_agent.contracts.codec import load_json
from mindie_agent.contracts.kernel import (
    KERNEL_CODEC,
    SKU_TABLE_VERSION,
    TILE_PROBLEM_SCHEMA,
    UINT64_MAX,
    Buffer,
    Capability,
    FieldKind,
    KernelBackend,
    Memory,
    MemoryPeakSummary,
    Parameter,
    ParameterABI,
    Peak,
    PostCompileResourceCheck,
    QuantSpec,
    RejectionSummary,
    ResourcePlan,
    Role,
    SkuHardwareProfile,
    SolveResult,
    SolveStatus,
    SplitKReductionSpec,
    SyncKind,
    SyncLifecycleCheck,
    SyncUse,
    TileCandidate,
    TileCoreMappingKind,
    TileDataflowKind,
    TileEpilogueKind,
    TileEpiloguePathKind,
    TilePackAxis,
    TilePanelOrderKind,
    TileProblem,
    TileScaleAxis,
    TileScaleLayout,
    TileSearchConstraints,
    TileTailPolicy,
    VariantSpec,
    resolve_exact_sku_profile,
)
from mindie_agent.contracts.reconciliation import ReconciliationStepPhase
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.kernel.api import byte_range, check_capacity, check_sync

_JsonValue: TypeAlias = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]

SOLVER_RULES_VERSION: str = "tile-solve-gemm/1"

REGISTERED_TILE_CONSTEXPR_KEYS: frozenset[str] = frozenset(
    {
        "TILE_BM",
        "TILE_BN",
        "TILE_BK",
        "TILE_L0_BK",
        "L1_STAGES",
        "L0_STAGES",
        "SPLIT_K",
        "DATAFLOW_KIND",
        "CORE_MAPPING",
        "EPILOGUE_PATH",
        "TARGET_SKU_ARCH_ID",
    }
)

_DTYPE_BITS: dict[str, int] = {
    "uint1": 1,
    "bool": 8,
    "int4": 4,
    "uint4": 4,
    "fp4_e2m1": 4,
    "int8": 8,
    "uint8": 8,
    "hif8": 8,
    "fp8_e4m3": 8,
    "fp8_e5m2": 8,
    "fp8_e8m0": 8,
    "bf16": 16,
    "fp16": 16,
    "int16": 16,
    "uint16": 16,
    "fp32": 32,
    "int32": 32,
    "uint32": 32,
    "fp64": 64,
    "int64": 64,
    "uint64": 64,
}

_ENUM_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_AIC_ENDPOINTS: frozenset[str] = frozenset({"AIC", "CUBE", "MTE1", "FIXPIPE"})
_AIV_ENDPOINTS: frozenset[str] = frozenset({"AIV", "AIV0", "AIV1", "AIV_GROUP", "VEC"})
_DEFAULT_BM_CHOICES: tuple[int, ...] = (32, 64, 128, 256)
_DEFAULT_BN_CHOICES: tuple[int, ...] = (32, 64, 128, 256)
_DEFAULT_BK_CHOICES: tuple[int, ...] = (32, 64, 128, 256)
_DEFAULT_L1_STAGES: tuple[int, ...] = (1, 2)
_DEFAULT_L0_STAGES: tuple[int, ...] = (1, 2)
_DEFAULT_DATAFLOWS: tuple[TileDataflowKind, ...] = (
    "a_stationary",
    "b_stationary",
    "output_stationary",
)


def ceil_div(n: int, d: int) -> int:
    if d <= 0:
        raise ValueError("divisor must be positive")
    return (n + d - 1) // d


def align_up(n: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError("alignment must be a positive power of two")
    return ((n + alignment - 1) // alignment) * alignment


def dtype_bits(dtype: str) -> int:
    bits = _DTYPE_BITS.get(dtype)
    if bits is None:
        raise ValueError(f"unsupported dtype for tile-solve: {dtype!r}")
    return bits


def packed_row_bytes(elems_along_pack_axis: int, bits_per_elem: int, *, alignment: int = 1) -> int:
    """Round packed sub-byte elements UP per row along the packing axis BEFORE alignment/padding."""
    if type(elems_along_pack_axis) is not int or elems_along_pack_axis < 0:
        raise ValueError("elems_along_pack_axis must be a non-negative integer")
    if type(bits_per_elem) is not int or bits_per_elem <= 0:
        raise ValueError("bits_per_elem must be a positive integer")
    raw_bytes = (elems_along_pack_axis * bits_per_elem + 7) // 8
    return align_up(raw_bytes, alignment)


def packed_matrix_bytes(
    outer_rows: int,
    inner_elems: int,
    bits_per_elem: int,
    *,
    row_alignment: int = 1,
) -> int:
    """Compute physical matrix byte footprint by rounding each row along the packing axis first."""
    if type(outer_rows) is not int or outer_rows < 0:
        raise ValueError("outer_rows must be a non-negative integer")
    if outer_rows == 0 or inner_elems == 0:
        return 0
    return outer_rows * packed_row_bytes(inner_elems, bits_per_elem, alignment=row_alignment)


def quant_scale_bytes(
    outer_rows: int,
    group_dim_elems: int,
    quant: QuantSpec | None,
    *,
    alignment: int,
    operand_bits: int | None = None,
) -> int:
    """Compute aligned per-group quantization scale bytes for a quantized operand (bits <= 8)."""
    if quant is None or quant.group_size == 0 or outer_rows == 0 or group_dim_elems == 0:
        return 0
    if operand_bits is not None and operand_bits > 8:
        return 0
    groups = ceil_div(group_dim_elems, quant.group_size)
    scale_bits = dtype_bits(quant.scale_dtype)
    row_scale_bytes = packed_row_bytes(groups, scale_bits, alignment=alignment)
    return outer_rows * row_scale_bytes


def _operand_physical_dims(
    row_dim: int,
    k_dim: int,
    *,
    row_axis: Literal["m", "n"],
    trans: bool,
    bits: int,
    quant: QuantSpec | None,
) -> tuple[int, int]:
    """Return `(outer_rows, inner_packed_elems)` respecting transpose flags and low-bit `pack_axis`."""
    if quant is not None and bits <= 8:
        if quant.pack_axis == "k":
            return row_dim, k_dim
        if quant.pack_axis == row_axis:
            return k_dim, row_dim
    if row_axis == "m":
        return (k_dim, row_dim) if trans else (row_dim, k_dim)
    return (row_dim, k_dim) if trans else (k_dim, row_dim)


def _operand_quant_scale_bytes(
    row_dim: int,
    k_dim: int,
    *,
    row_axis: Literal["m", "n"],
    bits: int,
    quant: QuantSpec | None,
    alignment: int,
) -> int:
    """Compute aligned scale bytes for operand A (`m`) or B (`n`), gating strictly on `bits <= 8`."""
    if quant is None or bits > 8 or row_dim == 0 or k_dim == 0:
        return 0
    if quant.scale_axis == "none" or quant.group_size == 0:
        return 0
    if quant.scale_axis == "k":
        return quant_scale_bytes(row_dim, k_dim, quant, alignment=alignment, operand_bits=bits)
    if quant.scale_axis == row_axis:
        return quant_scale_bytes(k_dim, row_dim, quant, alignment=alignment, operand_bits=bits)
    return quant_scale_bytes(row_dim, 1, quant, alignment=alignment, operand_bits=bits)


def checked_byte_offset_u64(
    base_offset: int,
    index: int,
    stride_bytes: int,
    payload_bytes: int,
    allocation_bytes: int,
) -> tuple[int, int]:
    """Python mirror of `a5_tile_primitives.hpp:checked_byte_offset_u64` delegating to `byte_range`."""
    return byte_range(index, stride_bytes, payload_bytes, allocation_bytes, base=base_offset)


def validate_constexpr_params(params: Sequence[tuple[str, int | str]]) -> tuple[tuple[str, int | str], ...]:
    """Validate exported tile constexpr table: registered names, strict int/enum values, no bool/raw text."""
    seen: set[str] = set()
    validated: list[tuple[str, int | str]] = []
    for key, val in params:
        if type(key) is not str or key not in REGISTERED_TILE_CONSTEXPR_KEYS:
            raise ValueError(f"unregistered tile constexpr key: {key!r}")
        if key in seen:
            raise ValueError(f"duplicate tile constexpr key: {key!r}")
        seen.add(key)
        if type(val) is bool:
            raise ValueError(f"boolean value is forbidden for tile constexpr {key!r}; use explicit int or enum")
        if type(val) is int:
            if val < 0 or val > UINT64_MAX:
                raise ValueError(f"integer constexpr {key!r}={val} out of uint64 range")
        elif type(val) is str:
            if not _ENUM_TOKEN_RE.fullmatch(val):
                raise ValueError(f"invalid enum token for constexpr {key!r}: {val!r}")
        else:
            raise ValueError(f"unsupported constexpr value type for {key!r}: {type(val).__name__}")
        validated.append((key, val))
    return tuple(validated)


def _endpoint_domain(name: str) -> Literal["aic", "aiv", "shared"]:
    upper = name.strip().upper()
    if upper in _AIC_ENDPOINTS:
        return "aic"
    if upper in _AIV_ENDPOINTS or upper.startswith("AIV"):
        return "aiv"
    return "shared"


def verify_sync_lifecycle(
    uses: Sequence[SyncUse],
    profile: SkuHardwareProfile,
    *,
    stages: int = 1,
    loop_steps: int = 8,
    require_mix_consumers: bool = False,
    available_aiv: int | None = None,
) -> SyncLifecycleCheck:
    """Verify pool availability, cross-core/intra-core separation, allocated AIV feasibility, closed loops, reuse, and drain."""
    effective_aiv = profile.aiv_count if available_aiv is None else available_aiv
    if type(effective_aiv) is not int or effective_aiv <= 0 or effective_aiv > profile.aiv_count:
        return SyncLifecycleCheck(
            valid=False,
            reason=f"sync_insufficient_aiv_allocation:available_aiv={effective_aiv} outside [1, {profile.aiv_count}]",
            pools_checked=(),
            cross_core_flags_used=(),
            intra_core_events_used=(),
            buffer_mutexes_used=(),
            closed_loops=False,
            cross_iter_reuse_safe=False,
            head_tail_drain_safe=False,
        )
    pools_checked: list[str] = []
    cross_flags: set[int] = set()
    intra_events: set[int] = set()
    buf_mutexes: set[int] = set()

    try:
        check_sync(uses)
    except ValueError as exc:
        return SyncLifecycleCheck(
            valid=False,
            reason=f"sync_reuse_hazard:{exc}",
            pools_checked=("pipe_event", "buffer_mutex", "cross_core_flag"),
            cross_core_flags_used=(),
            intra_core_events_used=(),
            buffer_mutexes_used=(),
            closed_loops=False,
            cross_iter_reuse_safe=False,
            head_tail_drain_safe=False,
        )

    fwd_cross_edges: list[SyncUse] = []
    rev_cross_edges: list[SyncUse] = []
    head_tail_ok = True
    closed_loops_ok = True
    cross_iter_ok = True

    for use in uses:
        if use.kind is SyncKind.PIPE_EVENT:
            pools_checked.append("pipe_event")
            if use.index >= profile.max_pipe_events:
                return SyncLifecycleCheck(
                    valid=False,
                    reason=f"sync_pool_unavailable:pipe_event {use.index} >= {profile.max_pipe_events} on {profile.sku}",
                    pools_checked=tuple(dict.fromkeys(pools_checked)),
                    cross_core_flags_used=tuple(sorted(cross_flags)),
                    intra_core_events_used=tuple(sorted(intra_events)),
                    buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                    closed_loops=False,
                    cross_iter_reuse_safe=False,
                    head_tail_drain_safe=False,
                )
            intra_events.add(use.index)
        elif use.kind is SyncKind.BUFFER_MUTEX:
            pools_checked.append("buffer_mutex")
            if not profile.has_buf_mutex or use.index >= profile.max_buf_mutex:
                return SyncLifecycleCheck(
                    valid=False,
                    reason=f"sync_pool_unavailable:buffer_mutex {use.index} unavailable on {profile.sku} (max={profile.max_buf_mutex})",
                    pools_checked=tuple(dict.fromkeys(pools_checked)),
                    cross_core_flags_used=tuple(sorted(cross_flags)),
                    intra_core_events_used=tuple(sorted(intra_events)),
                    buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                    closed_loops=False,
                    cross_iter_reuse_safe=False,
                    head_tail_drain_safe=False,
                )
            buf_mutexes.add(use.index)
        elif use.kind is SyncKind.CROSS_CORE_FLAG:
            pools_checked.append("cross_core_flag")
            if use.index >= profile.max_ffts_cross_core_flags:
                return SyncLifecycleCheck(
                    valid=False,
                    reason=f"sync_pool_unavailable:cross_core_flag {use.index} >= {profile.max_ffts_cross_core_flags}",
                    pools_checked=tuple(dict.fromkeys(pools_checked)),
                    cross_core_flags_used=tuple(sorted(cross_flags)),
                    intra_core_events_used=tuple(sorted(intra_events)),
                    buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                    closed_loops=False,
                    cross_iter_reuse_safe=False,
                    head_tail_drain_safe=False,
                )
            cross_flags.add(use.index)

        prod_dom = _endpoint_domain(use.producer)
        cons_doms = {_endpoint_domain(c) for c in use.consumers}
        is_cross_core = (prod_dom == "aic" and "aiv" in cons_doms) or (
            prod_dom == "aiv" and "aic" in cons_doms
        )
        if is_cross_core and use.kind is SyncKind.PIPE_EVENT:
            return SyncLifecycleCheck(
                valid=False,
                reason=(
                    f"sync_pool_separation_violation:cross-core handoff {use.producer}->{use.consumers} "
                    "cannot borrow intra-core pipe_event pool"
                ),
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=False,
            )
        if not is_cross_core and use.kind is SyncKind.CROSS_CORE_FLAG:
            return SyncLifecycleCheck(
                valid=False,
                reason=(
                    f"sync_pool_separation_violation:intra-core edge {use.producer}->{use.consumers} "
                    "must use intra-core pipe_event, not cross_core_flag"
                ),
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=False,
            )

        if use.kind is SyncKind.CROSS_CORE_FLAG:
            if prod_dom == "aic" and "aiv" in cons_doms:
                fwd_cross_edges.append(use)
            elif prod_dom == "aiv" and "aic" in cons_doms:
                rev_cross_edges.append(use)

        if use.release > loop_steps:
            head_tail_ok = False

    if require_mix_consumers:
        if effective_aiv < profile.cube_vec_ratio:
            return SyncLifecycleCheck(
                valid=False,
                reason=(
                    f"sync_insufficient_aiv_allocation:1C{profile.cube_vec_ratio}V MIX epilogue requires "
                    f">= {profile.cube_vec_ratio} AIVs, got available_aiv={effective_aiv}"
                ),
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )
        if not fwd_cross_edges:
            return SyncLifecycleCheck(
                valid=False,
                reason="sync_missing_cross_core_forward_edge:MIX epilogue requires AIC->AIV cross_core_flag",
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )
        for fwd in fwd_cross_edges:
            norm_cons = {c.strip().lower() for c in fwd.consumers}
            if len(norm_cons) > effective_aiv:
                return SyncLifecycleCheck(
                    valid=False,
                    reason=(
                        f"sync_insufficient_aiv_allocation:handoff {fwd.producer}->{fwd.consumers} "
                        f"requires {len(norm_cons)} AIV consumers > available_aiv={effective_aiv}"
                    ),
                    pools_checked=tuple(dict.fromkeys(pools_checked)),
                    cross_core_flags_used=tuple(sorted(cross_flags)),
                    intra_core_events_used=tuple(sorted(intra_events)),
                    buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                    closed_loops=False,
                    cross_iter_reuse_safe=False,
                    head_tail_drain_safe=head_tail_ok,
                )
            if profile.cube_vec_ratio == 2 and not {"aiv0", "aiv1"}.issubset(norm_cons):
                closed_loops_ok = False
                return SyncLifecycleCheck(
                    valid=False,
                    reason=(
                        f"sync_unclosed_mix_consumers:1C2V handoff {fwd.producer}->{fwd.consumers} "
                        "must release both aiv0 and aiv1 (including tail blocks)"
                    ),
                    pools_checked=tuple(dict.fromkeys(pools_checked)),
                    cross_core_flags_used=tuple(sorted(cross_flags)),
                    intra_core_events_used=tuple(sorted(intra_events)),
                    buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                    closed_loops=False,
                    cross_iter_reuse_safe=False,
                    head_tail_drain_safe=head_tail_ok,
                )

    if fwd_cross_edges:
        if not rev_cross_edges:
            closed_loops_ok = False
            cross_iter_ok = False
            return SyncLifecycleCheck(
                valid=False,
                reason="sync_unclosed_reverse_credit:forward cross_core_flag requires paired reverse ack flag",
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )
        fwd_ids = {e.index for e in fwd_cross_edges}
        rev_ids = {e.index for e in rev_cross_edges}
        if fwd_ids & rev_ids:
            cross_iter_ok = False
            return SyncLifecycleCheck(
                valid=False,
                reason=f"sync_flag_id_collision:forward and reverse cross-core flags share ID {sorted(fwd_ids & rev_ids)}",
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )
        if stages > profile.max_ffts_reverse_depth:
            cross_iter_ok = False
            return SyncLifecycleCheck(
                valid=False,
                reason=f"sync_ffts_counter_overflow:stages={stages} > max_ffts_reverse_depth={profile.max_ffts_reverse_depth}",
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=closed_loops_ok,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )
        latest_fwd_first = max(e.first for e in fwd_cross_edges)
        earliest_rev_release = min(e.release for e in rev_cross_edges)
        if earliest_rev_release <= latest_fwd_first:
            cross_iter_ok = False
            return SyncLifecycleCheck(
                valid=False,
                reason="sync_reverse_ack_before_forward_produce:invalid cross-iteration credit order",
                pools_checked=tuple(dict.fromkeys(pools_checked)),
                cross_core_flags_used=tuple(sorted(cross_flags)),
                intra_core_events_used=tuple(sorted(intra_events)),
                buffer_mutexes_used=tuple(sorted(buf_mutexes)),
                closed_loops=False,
                cross_iter_reuse_safe=False,
                head_tail_drain_safe=head_tail_ok,
            )

    if not head_tail_ok:
        return SyncLifecycleCheck(
            valid=False,
            reason=f"sync_drain_overrun:event release exceeds loop_steps={loop_steps}",
            pools_checked=tuple(dict.fromkeys(pools_checked)),
            cross_core_flags_used=tuple(sorted(cross_flags)),
            intra_core_events_used=tuple(sorted(intra_events)),
            buffer_mutexes_used=tuple(sorted(buf_mutexes)),
            closed_loops=closed_loops_ok,
            cross_iter_reuse_safe=cross_iter_ok,
            head_tail_drain_safe=False,
        )

    return SyncLifecycleCheck(
        valid=True,
        reason="ok",
        pools_checked=tuple(dict.fromkeys(pools_checked)),
        cross_core_flags_used=tuple(sorted(cross_flags)),
        intra_core_events_used=tuple(sorted(intra_events)),
        buffer_mutexes_used=tuple(sorted(buf_mutexes)),
        closed_loops=closed_loops_ok,
        cross_iter_reuse_safe=cross_iter_ok,
        head_tail_drain_safe=head_tail_ok,
    )


def _gemm_abi() -> ParameterABI:
    return ParameterABI(
        fields=(
            Parameter("lhs_gm", FieldKind.POINTER, 0, 8, 8),
            Parameter("rhs_gm", FieldKind.POINTER, 8, 8, 8),
            Parameter("out_gm", FieldKind.POINTER, 16, 8, 8),
            Parameter("workspace_gm", FieldKind.POINTER, 24, 8, 8),
            Parameter("m_dim", FieldKind.UNSIGNED, 32, 4, 4),
            Parameter("n_dim", FieldKind.UNSIGNED, 36, 4, 4),
            Parameter("k_dim", FieldKind.UNSIGNED, 40, 4, 4),
            Parameter("split_k", FieldKind.UNSIGNED, 44, 4, 4),
        ),
        size=48,
        alignment=8,
    )


def _check_problem_addressing(problem: TileProblem) -> tuple[bool, str]:
    """Verify 64-bit byte ranges for A, B, and Out using upper-bound dimensions and packed row strides."""
    a_bits = problem.quant.a_bits if problem.quant is not None else dtype_bits(problem.dtype_a)
    b_bits = problem.quant.b_bits if problem.quant is not None else dtype_bits(problem.dtype_b)
    out_bits = dtype_bits(problem.dtype_out)

    a_outer, a_inner = _operand_physical_dims(
        problem.max_m, problem.max_k, row_axis="m", trans=problem.trans_a, bits=a_bits, quant=problem.quant
    )
    b_outer, b_inner = _operand_physical_dims(
        problem.max_n, problem.max_k, row_axis="n", trans=problem.trans_b, bits=b_bits, quant=problem.quant
    )
    out_outer, out_inner = problem.max_m, problem.max_n

    specs = (
        ("A", a_outer, a_inner, a_bits, problem.stride_a_bytes, problem.alloc_a_bytes),
        ("B", b_outer, b_inner, b_bits, problem.stride_b_bytes, problem.alloc_b_bytes),
        ("Out", out_outer, out_inner, out_bits, problem.stride_out_bytes, problem.alloc_out_bytes),
    )
    for name, outer, inner, bits, stride, alloc in specs:
        if outer == 0 or inner == 0:
            continue
        row_bytes = packed_row_bytes(inner, bits, alignment=1)
        eff_stride = row_bytes if stride is None else stride
        if eff_stride < row_bytes:
            return False, f"address_overflow:{name} stride {eff_stride} < packed row bytes {row_bytes}"
        required_total = (outer - 1) * eff_stride + row_bytes
        if required_total > UINT64_MAX:
            return False, f"address_overflow:{name} extent {required_total} exceeds uint64 range"
        eff_alloc = required_total if alloc is None else alloc
        try:
            checked_byte_offset_u64(0, 0, eff_stride, row_bytes, eff_alloc)
            checked_byte_offset_u64(0, outer - 1, eff_stride, row_bytes, eff_alloc)
        except ValueError as exc:
            return False, f"address_overflow:{name}:{exc}"
    return True, "ok"


def _l0_element_bytes(bits: int) -> int:
    """L0A/L0B MMA operand storage width (sub-byte unpacked to FP8/1B or BF16/2B when needed)."""
    if bits <= 8:
        return 1
    if bits <= 16:
        return 2
    return 4


def _peak_summary(peak: Peak) -> MemoryPeakSummary:
    if peak.live:
        first = min(item.buffer.first for item in peak.live)
        release = max(item.buffer.release for item in peak.live)
        names = tuple(item.buffer.name for item in peak.live)
    else:
        first, release = 0, 0
        names = ()
    return MemoryPeakSummary(
        memory=peak.capacity.memory,
        capacity_bytes=peak.capacity.size,
        required_bytes=peak.required,
        fits=peak.fits,
        peak_at=peak.at,
        live_buffers=names,
        live_interval=(first, release),
    )


def _estimate_wave_efficiency(
    m: int,
    n: int,
    bm: int,
    bn: int,
    split_k: int,
    compute_groups: int,
) -> tuple[int, float]:
    tiles_m = ceil_div(m, bm)
    tiles_n = ceil_div(n, bn)
    total_tiles = tiles_m * tiles_n * split_k
    if total_tiles == 0:
        return 0, 0.0
    waves = ceil_div(total_tiles, compute_groups)
    uniform_eta = total_tiles / float(waves * compute_groups)
    # Adjust for tail imbalance when M or N has partial last tiles.
    if m % bm == 0 and n % bn == 0:
        return total_tiles, round(uniform_eta, 6)
    tile_works: list[int] = []
    for mi in range(tiles_m):
        vm = min(bm, m - mi * bm)
        for ni in range(tiles_n):
            vn = min(bn, n - ni * bn)
            area = vm * vn
            for _ in range(split_k):
                tile_works.append(area)
    group_loads = [0] * compute_groups
    for idx, work in enumerate(tile_works):
        group_loads[idx % compute_groups] += work
    max_load = max(group_loads)
    total_work = sum(tile_works)
    tail_eta = total_work / float(max_load * compute_groups) if max_load > 0 else 0.0
    return total_tiles, round(min(uniform_eta, tail_eta), 6)


def evaluate_dense_gemm_candidate(
    problem: TileProblem,
    *,
    bm: int,
    bn: int,
    bk: int,
    l0_bk: int,
    l1_stages: int,
    l0_stages: int,
    split_k: int,
    dataflow: TileDataflowKind,
    core_mapping: TileCoreMappingKind,
    panel_order: TilePanelOrderKind,
    epilogue_path: TileEpiloguePathKind,
) -> tuple[TileCandidate | None, tuple[str, str] | None]:
    """Evaluate one dense GEMM tile candidate against all addressing, SRAM, sync, and Split-K gates."""
    profile = resolve_exact_sku_profile(problem.sku)
    a_bits = problem.quant.a_bits if problem.quant is not None else dtype_bits(problem.dtype_a)
    b_bits = problem.quant.b_bits if problem.quant is not None else dtype_bits(problem.dtype_b)
    out_bits = dtype_bits(problem.dtype_out)
    acc_bytes = ceil_div(dtype_bits(problem.dtype_acc), 8)
    out_bytes = ceil_div(out_bits, 8)
    tag = (
        f"BM={bm},BN={bn},BK={bk},L0_BK={l0_bk},L1s={l1_stages},L0s={l0_stages},"
        f"SK={split_k},df={dataflow},epi={epilogue_path}"
    )

    k_gran = 32 if min(a_bits, b_bits) <= 8 else 16
    if bm <= 0 or bn <= 0 or bk <= 0 or l0_bk <= 0:
        return None, ("invalid_tile_dims", f"{tag}: tile dimensions must be positive")
    if bm % 16 != 0 or bn % 16 != 0 or bk % k_gran != 0 or l0_bk % k_gran != 0:
        return None, ("alignment_violation", f"{tag}: tile dims must align to M/N%16==0 and K%{k_gran}==0")
    if l0_bk > bk or bk % l0_bk != 0:
        return None, ("alignment_violation", f"{tag}: l0_bk={l0_bk} must evenly divide bk={bk}")

    if problem.tail_policy == "exact_only" and (
        problem.m % bm != 0 or problem.n % bn != 0 or problem.k % bk != 0
    ):
        return None, ("tail_policy_exact_only", f"{tag}: exact_only rejects non-divisible ({problem.m},{problem.n},{problem.k})")

    if problem.quant is not None and problem.quant.group_size > 0:
        gs = problem.quant.group_size
        sa = problem.quant.scale_axis
        if sa == "k" and (a_bits <= 8 or b_bits <= 8) and (bk % gs != 0 or l0_bk % gs != 0):
            return None, ("quant_group_misaligned", f"{tag}: BK={bk}/L0_BK={l0_bk} misaligned with group_size={gs}")
        if sa == "m" and a_bits <= 8 and bm % gs != 0:
            return None, ("quant_group_misaligned", f"{tag}: BM={bm} misaligned with m-axis group_size={gs}")
        if sa == "n" and b_bits <= 8 and bn % gs != 0:
            return None, ("quant_group_misaligned", f"{tag}: BN={bn} misaligned with n-axis group_size={gs}")

    if epilogue_path == "l0c_to_ub_direct" and not profile.has_l0c2ub:
        return None, ("epilogue_hw_unsupported", f"{tag}: {profile.sku} lacks direct L0C->UB Fixpipe path")

    if (dataflow == "split_k_reduce") != (split_k > 1):
        return None, ("dataflow_split_k_mismatch", f"{tag}: split_k_reduce requires split_k > 1")

    # Compulsory HBM bytes for dense GEMM (rounded per packed physical row first; scales only on quantized operands).
    a_full_outer, a_full_inner = _operand_physical_dims(
        problem.m, problem.k, row_axis="m", trans=problem.trans_a, bits=a_bits, quant=problem.quant
    )
    b_full_outer, b_full_inner = _operand_physical_dims(
        problem.n, problem.k, row_axis="n", trans=problem.trans_b, bits=b_bits, quant=problem.quant
    )
    compulsory_a = packed_matrix_bytes(a_full_outer, a_full_inner, a_bits) + _operand_quant_scale_bytes(
        problem.m, problem.k, row_axis="m", bits=a_bits, quant=problem.quant, alignment=1
    )
    compulsory_b = packed_matrix_bytes(b_full_outer, b_full_inner, b_bits) + _operand_quant_scale_bytes(
        problem.n, problem.k, row_axis="n", bits=b_bits, quant=problem.quant, alignment=1
    )
    compulsory_out = packed_matrix_bytes(problem.m, problem.n, out_bits)

    launch_count = 1
    extra_gm_bytes = 0
    split_k_spec: SplitKReductionSpec | None = None
    if split_k > 1:
        k_tiles_total = ceil_div(problem.k, bk)
        if problem.k < split_k * bk or k_tiles_total < split_k:
            return None, ("empty_slice", f"{tag}: K={problem.k} cannot form {split_k} non-empty BK={bk} slices")
        launch_count = 2
        if launch_count > problem.max_launches:
            return None, ("launch_budget_exceeded", f"{tag}: split_k requires {launch_count} launches > max_launches={problem.max_launches}")
        workspace_bytes = split_k * align_up(problem.max_m, bm) * align_up(problem.max_n, bn) * acc_bytes
        if workspace_bytes > problem.max_workspace_bytes:
            return None, (
                "workspace_budget_exceeded",
                f"{tag}: split_k workspace {workspace_bytes} B > max_workspace_bytes={problem.max_workspace_bytes} B",
            )
        handoff_bytes = split_k * problem.m * problem.n * acc_bytes
        extra_gm_bytes += 2 * handoff_bytes
        stage_hbm_bytes = compulsory_a + compulsory_b + compulsory_out + 2 * handoff_bytes
        split_k_spec = SplitKReductionSpec(
            partial_stage="gemm_split_k_partial",
            reduce_stage="gemm_split_k_reduce",
            handoff_bytes=handoff_bytes,
            stage_hbm_bytes=max(stage_hbm_bytes, 1),
            reason="deterministic_slice_order_split_k_reduction",
        )
        if not split_k_spec.within_budget:
            return None, (
                "split_k_budget_exceeded",
                f"{tag}: SplitK handoff ratio {split_k_spec.handoff_ratio:.4f} > 0.05 budget",
            )

    if epilogue_path == "l0c_to_gm_to_ub":
        bounce_bytes = 2 * problem.m * problem.n * acc_bytes
        extra_gm_bytes += bounce_bytes

    # Construct true half-open producer/consumer liveness buffers across ALL 5 SRAM arenas.
    sub_steps = bk // l0_bk
    a_tile_outer, a_tile_inner = _operand_physical_dims(
        bm, bk, row_axis="m", trans=problem.trans_a, bits=a_bits, quant=problem.quant
    )
    b_tile_outer, b_tile_inner = _operand_physical_dims(
        bn, bk, row_axis="n", trans=problem.trans_b, bits=b_bits, quant=problem.quant
    )
    a_tile_bytes = packed_matrix_bytes(a_tile_outer, a_tile_inner, a_bits, row_alignment=1) + _operand_quant_scale_bytes(
        bm, bk, row_axis="m", bits=a_bits, quant=problem.quant, alignment=profile.dma_alignment_bytes
    )
    b_tile_bytes = packed_matrix_bytes(b_tile_outer, b_tile_inner, b_bits, row_alignment=1) + _operand_quant_scale_bytes(
        bn, bk, row_axis="n", bits=b_bits, quant=problem.quant, alignment=profile.dma_alignment_bytes
    )
    a_tail_bytes = (
        packed_row_bytes(a_tile_inner, a_bits, alignment=profile.dma_alignment_bytes)
        if problem.m % bm != 0 and problem.tail_policy == "zero_pad"
        else 0
    )
    b_tail_bytes = (
        packed_row_bytes(b_tile_inner, b_bits, alignment=profile.dma_alignment_bytes)
        if problem.n % bn != 0 and problem.tail_policy == "zero_pad"
        else 0
    )

    l1_a_release = (3 + sub_steps) if dataflow == "a_stationary" else (2 + sub_steps)
    l1_b_release = (3 + sub_steps) if dataflow == "b_stationary" else (2 + sub_steps)

    l0a_single = bm * l0_bk * _l0_element_bytes(a_bits)
    l0b_single = bn * l0_bk * _l0_element_bytes(b_bits)
    l0c_single = bm * bn * acc_bytes

    buffers: list[Buffer] = [
        Buffer("l1_a_panel", Memory.L1, a_tile_bytes, profile.dma_alignment_bytes, l1_stages, 0, l1_a_release, tail_bytes=a_tail_bytes),
        Buffer("l1_b_panel", Memory.L1, b_tile_bytes, profile.dma_alignment_bytes, l1_stages, 0, l1_b_release, tail_bytes=b_tail_bytes),
        Buffer("l0a_fractal", Memory.L0A, l0a_single, profile.fractal_alignment_bytes, l0_stages, 1, 2 + sub_steps),
        Buffer("l0b_fractal", Memory.L0B, l0b_single, profile.fractal_alignment_bytes, l0_stages, 1, 2 + sub_steps),
        Buffer("l0c_accum", Memory.L0C, l0c_single, profile.fractal_alignment_bytes, 1, 2, 3 + sub_steps),
    ]

    needs_aiv = problem.epilogue != "none" or epilogue_path != "l0c_to_gm_direct"
    required_aiv_per_group = problem.required_aiv_per_group(needs_aiv=needs_aiv)
    active_core_groups = problem.feasible_core_groups(needs_aiv=needs_aiv)
    if needs_aiv and active_core_groups <= 0:
        return None, (
            "insufficient_aiv_allocation",
            f"{tag}: fused 1C{required_aiv_per_group}V epilogue requires >= {required_aiv_per_group} AIV consumers "
            f"per AIC group, got available_aiv={problem.available_aiv}",
        )
    aiv_rows = ceil_div(bm, required_aiv_per_group) if needs_aiv else ceil_div(bm, profile.cube_vec_ratio)
    if needs_aiv:
        ub_in_bytes = aiv_rows * bn * acc_bytes
        ub_out_bytes = aiv_rows * bn * out_bytes
        ub_copies = 2 if l0_stages >= 2 else 1
        buffers.append(
            Buffer("ub_epilogue_in", Memory.UB, ub_in_bytes, profile.dma_alignment_bytes, ub_copies, 2 + sub_steps, 4 + sub_steps)
        )
        if problem.epilogue in ("silu", "gated_silu", "bias_add"):
            tmp_copies = 2 if problem.epilogue == "gated_silu" else 1
            buffers.append(
                Buffer("ub_epilogue_tmp", Memory.UB, aiv_rows * bn * 4, profile.dma_alignment_bytes, tmp_copies, 2 + sub_steps, 4 + sub_steps)
            )
        buffers.append(
            Buffer("ub_epilogue_out", Memory.UB, ub_out_bytes, profile.dma_alignment_bytes, 1, 3 + sub_steps, 5 + sub_steps)
        )
        buffers.append(
            Buffer("ub_status", Memory.UB, profile.dma_alignment_bytes, profile.dma_alignment_bytes, 1, 2 + sub_steps, 5 + sub_steps)
        )
        loop_steps = 5 + sub_steps
    else:
        buffers.append(
            Buffer("ub_status", Memory.UB, profile.dma_alignment_bytes, profile.dma_alignment_bytes, 1, 2 + sub_steps, 3 + sub_steps)
        )
        loop_steps = 3 + sub_steps

    capacities = profile.default_capacities(
        compiler_reserve_ub=problem.compiler_reserve_ub,
        simd_stack_ub=problem.simd_stack_ub,
        simt_stack_ub=problem.simt_stack_ub,
        scratch_ub=problem.scratch_ub,
    )
    peaks = check_capacity(buffers, capacities)
    for peak in peaks:
        if not peak.fits:
            arena = peak.capacity.memory.value.lower()
            return None, (
                f"{arena}_overflow",
                f"{tag}: {peak.capacity.memory.value} required={peak.required} B > capacity={peak.capacity.size} B",
            )

    # Construct synchronization lifecycle separating intra-core PIPE_EVENT vs cross-core CROSS_CORE_FLAG.
    sync_uses: list[SyncUse] = [
        SyncUse(SyncKind.PIPE_EVENT, 0, "MTE2", ("MTE1",), 0, 1 + sub_steps),
    ]
    for step_idx in range(sub_steps):
        ev_id = 1 + (step_idx % 2)
        sync_uses.append(
            SyncUse(SyncKind.PIPE_EVENT, ev_id, "MTE1", ("CUBE",), 1 + step_idx, 2 + step_idx)
        )
    if needs_aiv:
        aiv_consumers = tuple(f"aiv{i}" for i in range(required_aiv_per_group))
        sync_uses.append(
            SyncUse(SyncKind.CROSS_CORE_FLAG, 0, "FIXPIPE", aiv_consumers, 2 + sub_steps, 3 + sub_steps)
        )
        sync_uses.append(
            SyncUse(SyncKind.CROSS_CORE_FLAG, 1, "aiv_group", ("FIXPIPE",), 3 + sub_steps, 4 + sub_steps)
        )
        if epilogue_path == "l0c_to_ub_direct" and profile.has_buf_mutex:
            sync_uses.append(
                SyncUse(SyncKind.BUFFER_MUTEX, 0, "FIXPIPE", aiv_consumers, 2 + sub_steps, 4 + sub_steps)
            )
        sync_uses.append(
            SyncUse(SyncKind.PIPE_EVENT, 3, "VEC", ("MTE3",), 3 + sub_steps, 5 + sub_steps)
        )

    sync_check = verify_sync_lifecycle(
        sync_uses,
        profile,
        stages=max(l1_stages, l0_stages),
        loop_steps=loop_steps,
        require_mix_consumers=needs_aiv,
        available_aiv=problem.available_aiv,
    )
    if not sync_check.valid:
        cat = sync_check.reason.partition(":")[0] or "sync_violation"
        return None, (cat, f"{tag}: {sync_check.reason}")

    # Static analytical screening cost derived from feasible AIC/AIV core ownership groups (never a silicon verdict).
    total_tiles, wave_eff = _estimate_wave_efficiency(
        problem.m, problem.n, bm, bn, split_k, active_core_groups
    )
    total_flops = 2 * problem.m * problem.n * problem.k
    peak_tflops = (
        profile.cube_fp8_peak_tflops if max(a_bits, b_bits) <= 8 else profile.cube_bf16_peak_tflops
    )
    eff_tflops = peak_tflops * (active_core_groups / float(profile.aic_count)) * max(wave_eff, 0.05)
    t_cube_us = total_flops / (eff_tflops * 1.0e6) if total_flops > 0 else 0.0

    # Estimate L1 reuse traffic multiplier based on dataflow and panel aspect ratio.
    tiles_m = ceil_div(problem.m, bm)
    tiles_n = ceil_div(problem.n, bn)
    if dataflow == "a_stationary":
        traffic_bytes = compulsory_a + compulsory_b * max(1, ceil_div(tiles_m, 2)) + compulsory_out + extra_gm_bytes
    elif dataflow == "b_stationary":
        traffic_bytes = compulsory_a * max(1, ceil_div(tiles_n, 2)) + compulsory_b + compulsory_out + extra_gm_bytes
    else:
        traffic_bytes = compulsory_a + compulsory_b + compulsory_out + extra_gm_bytes
    t_hbm_us = traffic_bytes / (profile.hbm_peak_bytes_per_s / 1.0e6)
    stage_overlap_factor = 0.88 if (l1_stages >= 2 and l0_stages >= 2) else 1.0
    subtile_overhead_us = 0.08 * max(0, sub_steps - 1)
    launch_overhead_us = 2.0 * launch_count
    sync_cost = float(len(sync_uses)) + (1.5 if needs_aiv else 0.0) + (0.5 * (sub_steps - 1))
    est_us = round(max(t_cube_us, t_hbm_us) * stage_overlap_factor + subtile_overhead_us + launch_overhead_us, 6)

    constexpr_params = validate_constexpr_params(
        (
            ("TILE_BM", bm),
            ("TILE_BN", bn),
            ("TILE_BK", bk),
            ("TILE_L0_BK", l0_bk),
            ("L1_STAGES", l1_stages),
            ("L0_STAGES", l0_stages),
            ("SPLIT_K", split_k),
            ("DATAFLOW_KIND", dataflow),
            ("CORE_MAPPING", core_mapping),
            ("EPILOGUE_PATH", epilogue_path),
            ("TARGET_SKU_ARCH_ID", profile.arch_id),
        )
    )

    candidate_id = (
        f"gemm_{dataflow}_m{bm}_n{bn}_k{bk}_l0k{l0_bk}_s{l1_stages}x{l0_stages}_sk{split_k}_{core_mapping}"
    )
    entries = ("gemm_split_k_partial", "gemm_split_k_reduce") if split_k > 1 else ("dense_gemm_kernel",)
    split_ops = (("gemm_partial",), ("gemm_reduce",)) if split_k > 1 else (("dense_gemm",),)
    variant = VariantSpec(
        name=candidate_id,
        split=split_ops,
        entries=entries,
        capability=Capability.SUPPORTED,
        abi=_gemm_abi(),
        transforms=(),
        buffers=tuple(buffers),
        sync=tuple(sync_uses),
    )
    res_plan = ResourcePlan(variant=variant, capacities=capacities)
    peak_summaries = tuple(_peak_summary(p) for p in peaks)

    return (
        TileCandidate(
            candidate_id=candidate_id,
            dataflow=dataflow,
            bm=bm,
            bn=bn,
            bk=bk,
            l0_bk=l0_bk,
            l1_stages=l1_stages,
            l0_stages=l0_stages,
            split_k=split_k,
            core_mapping=core_mapping,
            panel_order=panel_order,
            epilogue_path=epilogue_path,
            constexpr_params=constexpr_params,
            variant=variant,
            resource_plan=res_plan,
            peaks=peak_summaries,
            sync_check=sync_check,
            split_k_spec=split_k_spec,
            extra_gm_bytes=extra_gm_bytes,
            launch_count=launch_count,
            total_tiles=total_tiles,
            wave_efficiency=wave_eff,
            estimated_critical_path_us=est_us,
            sync_cost_score=round(sync_cost, 4),
            estimation_mode="static_analytical",
        ),
        None,
    )


def _problem_digest(problem: TileProblem) -> str:
    payload = json.dumps(asdict(problem), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _candidate_sort_key(c: TileCandidate) -> tuple[object, ...]:
    return (
        c.estimated_critical_path_us,
        c.extra_gm_bytes,
        round(1.0 - c.wave_efficiency, 6),
        c.sync_cost_score,
        c.dataflow,
        c.bm,
        c.bn,
        c.bk,
        c.l0_bk,
        c.l1_stages,
        c.l0_stages,
        c.split_k,
        c.core_mapping,
        c.epilogue_path,
    )


def _select_diverse_top_k(feasible: Sequence[TileCandidate], top_k: int) -> tuple[TileCandidate, ...]:
    """Preserve best representatives across distinct dataflow families before filling remaining Top-K slots."""
    ordered = sorted(feasible, key=_candidate_sort_key)
    if len(ordered) <= top_k:
        return tuple(ordered)

    by_flow: dict[str, list[TileCandidate]] = {}
    for cand in ordered:
        by_flow.setdefault(cand.dataflow, []).append(cand)

    # Order dataflow families by their best candidate so rank #1 is always globally optimal.
    flow_order = sorted(by_flow, key=lambda df: _candidate_sort_key(by_flow[df][0]))
    selected: list[TileCandidate] = []
    seen_ids: set[str] = set()
    for df in flow_order:
        if len(selected) >= top_k:
            break
        best = by_flow[df][0]
        selected.append(best)
        seen_ids.add(best.candidate_id)

    for cand in ordered:
        if len(selected) >= top_k:
            break
        if cand.candidate_id not in seen_ids:
            selected.append(cand)
            seen_ids.add(cand.candidate_id)

    return tuple(sorted(selected, key=_candidate_sort_key))


def solve_tile_problem(problem: TileProblem, *, top_k: int = 5) -> SolveResult:
    """Solve a `TileProblem` deterministically and return ranked feasible `TileCandidate`s."""
    if type(top_k) is not int or not (1 <= top_k <= 64):
        raise ValueError("--top-k must be an integer in [1, 64]")

    digest = _problem_digest(problem)
    profile = resolve_exact_sku_profile(problem.sku)

    if problem.op_kind != "dense_gemm":
        return SolveResult(
            status=SolveStatus.UNSUPPORTED,
            problem_digest=digest,
            sku=problem.sku,
            solver_rules_version=SOLVER_RULES_VERSION,
            sku_table_version=SKU_TABLE_VERSION,
            search_space_size=0,
            visited_count=0,
            feasible_count=0,
            rejections=(
                RejectionSummary(
                    category="unsupported_op_kind",
                    count=1,
                    first_counterexample=(
                        f"op_kind={problem.op_kind!r} is unsupported in dense_gemm solver "
                        "(Attention Split-KV is never conflated with GEMM Split-K)"
                    ),
                ),
            ),
            candidates=(),
            reason=f"op_kind={problem.op_kind!r} not supported by dense GEMM vertical slice",
        )

    if problem.m == 0 or problem.n == 0 or problem.k == 0:
        return SolveResult(
            status=SolveStatus.EMPTY_WORKLOAD,
            problem_digest=digest,
            sku=problem.sku,
            solver_rules_version=SOLVER_RULES_VERSION,
            sku_table_version=SKU_TABLE_VERSION,
            search_space_size=0,
            visited_count=0,
            feasible_count=0,
            rejections=(),
            candidates=(),
            reason=f"empty workload (M={problem.m}, N={problem.n}, K={problem.k}): zero tiles to schedule",
        )

    addr_ok, addr_msg = _check_problem_addressing(problem)
    if not addr_ok:
        return SolveResult(
            status=SolveStatus.EXHAUSTED_INFEASIBLE,
            problem_digest=digest,
            sku=problem.sku,
            solver_rules_version=SOLVER_RULES_VERSION,
            sku_table_version=SKU_TABLE_VERSION,
            search_space_size=0,
            visited_count=1,
            feasible_count=0,
            rejections=(RejectionSummary("address_overflow", 1, addr_msg),),
            candidates=(),
            reason=addr_msg,
        )

    cons = problem.constraints or TileSearchConstraints()
    bm_choices = cons.bm_choices or _DEFAULT_BM_CHOICES
    bn_choices = cons.bn_choices or _DEFAULT_BN_CHOICES
    bk_choices = cons.bk_choices or _DEFAULT_BK_CHOICES
    l1_choices = cons.l1_stage_choices or _DEFAULT_L1_STAGES
    l0_choices = cons.l0_stage_choices or _DEFAULT_L0_STAGES

    if problem.epilogue == "none":
        epilogue_path: TileEpiloguePathKind = "l0c_to_gm_direct"
    elif profile.has_l0c2ub:
        epilogue_path = "l0c_to_ub_direct"
    else:
        epilogue_path = "l0c_to_gm_to_ub"

    split_k_values: list[int] = [1]
    if cons.allow_split_k and problem.max_launches >= 2 and problem.max_workspace_bytes > 0:
        sk = 2
        while sk <= cons.max_split_k:
            split_k_values.append(sk)
            sk *= 2

    # Build deterministic candidate enumeration points.
    points: list[
        tuple[int, int, int, int, int, int, int, TileDataflowKind, TileCoreMappingKind, TilePanelOrderKind]
    ] = []
    for bm in bm_choices:
        for bn in bn_choices:
            for bk in bk_choices:
                if cons.l0_bk_choices:
                    l0_bks = cons.l0_bk_choices
                elif cons.allow_l0_subtile:
                    sub_list = [bk]
                    half = bk // 2
                    if half >= 32 and bk % half == 0:
                        sub_list.append(half)
                    quarter = bk // 4
                    if quarter >= 32 and bk % quarter == 0:
                        sub_list.append(quarter)
                    l0_bks = tuple(sub_list)
                else:
                    l0_bks = (bk,)

                for l0_bk in l0_bks:
                    for l1_s in l1_choices:
                        for l0_s in l0_choices:
                            for sk in split_k_values:
                                if sk == 1:
                                    for df in _DEFAULT_DATAFLOWS:
                                        if df == "a_stationary":
                                            cm: TileCoreMappingKind = "m_major"
                                            po: TilePanelOrderKind = "row_major_m"
                                        elif df == "b_stationary":
                                            cm = "n_major"
                                            po = "col_major_n"
                                        else:
                                            cm = "swizzle_8x"
                                            po = "swizzle_m_n"
                                        points.append((bm, bn, bk, l0_bk, l1_s, l0_s, sk, df, cm, po))
                                else:
                                    points.append(
                                        (bm, bn, bk, l0_bk, l1_s, l0_s, sk, "split_k_reduce", "split_k_group", "swizzle_m_n")
                                    )

    search_space_size = len(points)
    visited = 0
    budget_hit = False
    feasible: list[TileCandidate] = []
    rejection_counts: dict[str, int] = {}
    first_counterexample: dict[str, str] = {}

    for bm, bn, bk, l0_bk, l1_s, l0_s, sk, df, cm, po in points:
        if visited >= cons.search_budget:
            budget_hit = True
            break
        visited += 1
        cand, rej = evaluate_dense_gemm_candidate(
            problem,
            bm=bm,
            bn=bn,
            bk=bk,
            l0_bk=l0_bk,
            l1_stages=l1_s,
            l0_stages=l0_s,
            split_k=sk,
            dataflow=df,
            core_mapping=cm,
            panel_order=po,
            epilogue_path=epilogue_path,
        )
        if cand is not None:
            feasible.append(cand)
        elif rej is not None:
            cat, detail = rej
            rejection_counts[cat] = rejection_counts.get(cat, 0) + 1
            if cat not in first_counterexample:
                first_counterexample[cat] = detail

    rejections = tuple(
        RejectionSummary(cat, rejection_counts[cat], first_counterexample[cat])
        for cat in sorted(rejection_counts)
    )
    selected = _select_diverse_top_k(feasible, top_k)

    if selected:
        status = SolveStatus.SOLVED
        reason = f"selected {len(selected)} candidate(s) from {len(feasible)} feasible schedule(s)"
    elif budget_hit:
        status = SolveStatus.BUDGET_EXHAUSTED
        reason = f"search budget exhausted at {visited}/{search_space_size} candidates without a feasible schedule"
    else:
        status = SolveStatus.EXHAUSTED_INFEASIBLE
        reason = f"exhausted all {visited} candidates with zero feasible schedules"

    return SolveResult(
        status=status,
        problem_digest=digest,
        sku=problem.sku,
        solver_rules_version=SOLVER_RULES_VERSION,
        sku_table_version=SKU_TABLE_VERSION,
        search_space_size=search_space_size,
        visited_count=visited,
        feasible_count=len(feasible),
        rejections=rejections,
        candidates=selected,
        reason=reason,
    )


REQUIRED_TILE_MEMORY_ARENAS: frozenset[Memory] = frozenset(
    {Memory.L1, Memory.L0A, Memory.L0B, Memory.L0C, Memory.UB}
)


def _cross_check_peaks_against_actual(
    *,
    candidate_id: str,
    peak_by_mem: Mapping[Memory, tuple[int, int]],
    actual_usage_bytes: Mapping[Memory | str, int] | None,
) -> PostCompileResourceCheck:
    """Enforce complete applicable-arena post-compile resource cross-check against hardware capacities."""
    if actual_usage_bytes is None:
        return PostCompileResourceCheck(
            candidate_id=candidate_id,
            verified=False,
            mode="static_estimate_only",
            deltas_bytes=(),
            violations=(),
        )
    required_arenas = set(peak_by_mem.keys()) | set(REQUIRED_TILE_MEMORY_ARENAS)
    missing_plan_arenas = sorted(m.value for m in required_arenas - set(peak_by_mem.keys()))
    if missing_plan_arenas:
        raise ValueError(
            f"candidate {candidate_id!r} resource plan is missing required hardware capacity arena(s): "
            f"{missing_plan_arenas}"
        )

    normalized: dict[Memory, int] = {}
    for raw_mem, actual in actual_usage_bytes.items():
        mem_key = raw_mem.value if isinstance(raw_mem, Memory) else str(raw_mem).strip().upper()
        mem = Memory(mem_key)
        if mem in normalized:
            raise ValueError(f"duplicate compiled resource measurement for arena {mem.value!r}")
        if type(actual) is not int or actual < 0:
            raise ValueError(f"actual resource bytes for {mem.value} must be a non-negative integer")
        normalized[mem] = actual

    missing_actual = sorted(m.value for m in required_arenas - set(normalized.keys()))
    if not normalized or missing_actual:
        raise ValueError(
            f"incomplete compiler resource measurements for candidate {candidate_id!r}: "
            f"missing required memory arena(s) {missing_actual}; "
            f"all applicable arenas {sorted(m.value for m in required_arenas)} are required"
        )

    deltas: list[tuple[str, int]] = []
    violations: list[str] = []
    for mem in sorted(required_arenas, key=lambda m: m.value):
        actual = normalized[mem]
        required_est, capacity = peak_by_mem[mem]
        deltas.append((mem.value, actual - required_est))
        if actual > capacity:
            violations.append(
                f"{mem.value} post-compile usage {actual} B exceeds hardware capacity {capacity} B "
                f"(static estimate was {required_est} B)"
            )
    return PostCompileResourceCheck(
        candidate_id=candidate_id,
        verified=not violations,
        mode="post_compile_verified",
        deltas_bytes=tuple(deltas),
        violations=tuple(violations),
    )


def cross_check_compiled_resources(
    candidate: TileCandidate,
    actual_usage_bytes: Mapping[Memory | str, int] | None,
) -> PostCompileResourceCheck:
    """Cross-check static solver peaks against complete post-compile compiler/ELF resource usage across all arenas."""
    peak_by_mem = {p.memory: (p.required_bytes, p.capacity_bytes) for p in candidate.peaks}
    return _cross_check_peaks_against_actual(
        candidate_id=candidate.candidate_id,
        peak_by_mem=peak_by_mem,
        actual_usage_bytes=actual_usage_bytes,
    )


def cross_check_resource_plan(
    resource_plan: ResourcePlan,
    actual_usage_bytes: Mapping[Memory | str, int] | None,
    *,
    candidate_id: str | None = None,
) -> PostCompileResourceCheck:
    """Cross-check a serialized `ResourcePlan` against complete post-compile compiler measurements across all arenas."""
    peaks = check_capacity(resource_plan.variant.buffers, resource_plan.capacities)
    peak_by_mem = {p.capacity.memory: (p.required, p.capacity.size) for p in peaks}
    resolved_cid = candidate_id if candidate_id is not None and candidate_id.strip() else resource_plan.variant.name
    return _cross_check_peaks_against_actual(
        candidate_id=resolved_cid,
        peak_by_mem=peak_by_mem,
        actual_usage_bytes=actual_usage_bytes,
    )


def parse_tile_problem(raw: Mapping[str, object]) -> TileProblem:
    """Parse and strictly validate a `mindie-tile-problem/1` JSON mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError("tile problem must be a JSON object")
    schema = str(raw.get("schema", TILE_PROBLEM_SCHEMA))
    if schema != TILE_PROBLEM_SCHEMA:
        raise ValueError(f"unsupported tile problem schema {schema!r}; expected {TILE_PROBLEM_SCHEMA!r}")

    def _req_str(key: str) -> str:
        val = raw.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"tile problem requires non-empty string field {key!r}")
        return val.strip()

    def _req_int(key: str) -> int:
        val = raw.get(key)
        if type(val) is not int:
            raise ValueError(f"tile problem requires integer field {key!r}")
        return val

    def _opt_int(key: str, default: int | None = None) -> int | None:
        val = raw.get(key)
        if val is None:
            return default
        if type(val) is not int:
            raise ValueError(f"tile problem field {key!r} must be an integer")
        return val

    def _opt_bool(key: str, default: bool) -> bool:
        val = raw.get(key)
        if val is None:
            return default
        if type(val) is not bool:
            raise ValueError(f"tile problem field {key!r} must be a boolean")
        return val

    sku = _req_str("sku")
    profile = resolve_exact_sku_profile(sku)
    avail_aic = _opt_int("available_aic", profile.aic_count)
    avail_aiv = _opt_int("available_aiv", profile.aiv_count)
    assert avail_aic is not None and avail_aiv is not None

    m = _req_int("m")
    n = _req_int("n")
    k = _req_int("k")
    max_m = _opt_int("max_m", m)
    max_n = _opt_int("max_n", n)
    max_k = _opt_int("max_k", k)
    assert max_m is not None and max_n is not None and max_k is not None

    quant_obj: QuantSpec | None = None
    raw_quant = raw.get("quant")
    if raw_quant is not None:
        if not isinstance(raw_quant, Mapping):
            raise ValueError("tile problem 'quant' must be a JSON object")
        quant_obj = QuantSpec(
            a_bits=cast(int, raw_quant.get("a_bits", 16)),
            b_bits=cast(int, raw_quant.get("b_bits", 16)),
            pack_axis=cast(TilePackAxis, str(raw_quant.get("pack_axis", "none"))),
            group_size=cast(int, raw_quant.get("group_size", 0)),
            scale_axis=cast(TileScaleAxis, str(raw_quant.get("scale_axis", "none"))),
            scale_dtype=str(raw_quant.get("scale_dtype", "none")),
            scale_layout=cast(TileScaleLayout, str(raw_quant.get("scale_layout", "none"))),
        )

    cons_obj: TileSearchConstraints | None = None
    raw_cons = raw.get("constraints")
    if raw_cons is not None:
        if not isinstance(raw_cons, Mapping):
            raise ValueError("tile problem 'constraints' must be a JSON object")

        def _int_tuple(kname: str) -> tuple[int, ...]:
            seq = raw_cons.get(kname, ())
            if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence):
                raise ValueError(f"constraints.{kname} must be a list of integers")
            if any(type(item) is not int for item in seq):
                raise ValueError(f"constraints.{kname} must contain integers only")
            return tuple(int(item) for item in seq)

        cons_obj = TileSearchConstraints(
            bm_choices=_int_tuple("bm_choices"),
            bn_choices=_int_tuple("bn_choices"),
            bk_choices=_int_tuple("bk_choices"),
            l0_bk_choices=_int_tuple("l0_bk_choices"),
            l1_stage_choices=_int_tuple("l1_stage_choices"),
            l0_stage_choices=_int_tuple("l0_stage_choices"),
            allow_split_k=cast(bool, raw_cons.get("allow_split_k", True)),
            max_split_k=cast(int, raw_cons.get("max_split_k", 8)),
            allow_l0_subtile=cast(bool, raw_cons.get("allow_l0_subtile", True)),
            search_budget=cast(int, raw_cons.get("search_budget", 4096)),
        )

    role = Role(str(raw.get("role", Role.MAIN.value)))
    phase = cast(ReconciliationStepPhase, str(raw.get("phase", "decode")))
    region = str(raw.get("region", "dense_gemm")).strip() or "dense_gemm"
    shape_bucket = _opt_int("shape_bucket", max(1, max_m))
    assert shape_bucket is not None
    backend = KernelBackend(str(raw.get("backend", KernelBackend.DIRECT_ELF.value)))

    max_ws = _opt_int("max_workspace_bytes", 64 * 1024 * 1024)
    max_launches = _opt_int("max_launches", 2)
    comp_res = _opt_int("compiler_reserve_ub", 0)
    simd_stk = _opt_int("simd_stack_ub", 0)
    simt_stk = _opt_int("simt_stack_ub", 0)
    scratch = _opt_int("scratch_ub", 0)
    assert max_ws is not None and max_launches is not None
    assert comp_res is not None and simd_stk is not None and simt_stk is not None and scratch is not None

    return TileProblem(
        sku=sku,
        available_aic=avail_aic,
        available_aiv=avail_aiv,
        role=role,
        phase=phase,
        region=region,
        shape_bucket=shape_bucket,
        m=m,
        n=n,
        k=k,
        max_m=max_m,
        max_n=max_n,
        max_k=max_k,
        dtype_a=str(raw.get("dtype_a", "bf16")),
        dtype_b=str(raw.get("dtype_b", "bf16")),
        dtype_out=str(raw.get("dtype_out", "bf16")),
        dtype_acc=str(raw.get("dtype_acc", "fp32")),
        trans_a=_opt_bool("trans_a", False),
        trans_b=_opt_bool("trans_b", False),
        layout_a=str(raw.get("layout_a", "ND")),
        layout_b=str(raw.get("layout_b", "ND")),
        layout_out=str(raw.get("layout_out", "ND")),
        stride_a_bytes=_opt_int("stride_a_bytes"),
        stride_b_bytes=_opt_int("stride_b_bytes"),
        stride_out_bytes=_opt_int("stride_out_bytes"),
        alloc_a_bytes=_opt_int("alloc_a_bytes"),
        alloc_b_bytes=_opt_int("alloc_b_bytes"),
        alloc_out_bytes=_opt_int("alloc_out_bytes"),
        quant=quant_obj,
        tail_policy=cast(TileTailPolicy, str(raw.get("tail_policy", "mask_pad"))),
        max_workspace_bytes=max_ws,
        max_launches=max_launches,
        backend=backend,
        epilogue=cast(TileEpilogueKind, str(raw.get("epilogue", "none"))),
        compiler_reserve_ub=comp_res,
        simd_stack_ub=simd_stk,
        simt_stack_ub=simt_stk,
        scratch_ub=scratch,
        op_kind=str(raw.get("op_kind", "dense_gemm")),
        constraints=cons_obj,
        schema=schema,
    )


def load_tile_problem(path: Path) -> TileProblem:
    """Load and validate a `mindie-tile-problem/1` JSON file from disk."""
    read = safe_read_bounded(path, root=path.absolute().parent, max_bytes=4 << 20)
    if read.truncated:
        raise ValueError(f"oversized tile problem file: {path}")
    parsed = load_json(read.data, max_bytes=4 << 20)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"tile problem file must contain a JSON object: {path}")
    return parse_tile_problem(parsed)


def write_candidate_resource_plans(result: SolveResult, out_dir: Path) -> tuple[Path, ...]:
    """Emit `KERNEL_CODEC` ResourcePlan JSON wire files directly consumable by `mindie kernel check --resources`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, cand in enumerate(result.candidates, start=1):
        target = out_dir / f"candidate_{idx:02d}_{cand.candidate_id}.resource_plan.json"
        target.write_bytes(KERNEL_CODEC.dumps(cand.resource_plan))
        written.append(target)
    return tuple(written)


def solve_result_to_dict(
    result: SolveResult,
    *,
    emitted_resource_plans: Sequence[Path] = (),
) -> dict[str, _JsonValue]:
    """Serialize a `SolveResult` into a deterministic JSON-ready dictionary."""
    candidates_out: list[_JsonValue] = []
    for idx, cand in enumerate(result.candidates):
        peaks_out: list[_JsonValue] = [
            {
                "memory": p.memory.value,
                "capacity_bytes": p.capacity_bytes,
                "required_bytes": p.required_bytes,
                "fits": p.fits,
                "peak_at": p.peak_at,
                "live_buffers": list(p.live_buffers),
                "live_interval": list(p.live_interval),
            }
            for p in cand.peaks
        ]
        sync_out: dict[str, _JsonValue] = {
            "valid": cand.sync_check.valid,
            "reason": cand.sync_check.reason,
            "pools_checked": list(cand.sync_check.pools_checked),
            "cross_core_flags_used": list(cand.sync_check.cross_core_flags_used),
            "intra_core_events_used": list(cand.sync_check.intra_core_events_used),
            "buffer_mutexes_used": list(cand.sync_check.buffer_mutexes_used),
            "closed_loops": cand.sync_check.closed_loops,
            "cross_iter_reuse_safe": cand.sync_check.cross_iter_reuse_safe,
            "head_tail_drain_safe": cand.sync_check.head_tail_drain_safe,
        }
        split_k_out: _JsonValue = (
            {
                "partial_stage": cand.split_k_spec.partial_stage,
                "reduce_stage": cand.split_k_spec.reduce_stage,
                "handoff_bytes": cand.split_k_spec.handoff_bytes,
                "stage_hbm_bytes": cand.split_k_spec.stage_hbm_bytes,
                "reason": cand.split_k_spec.reason,
                "handoff_ratio": cand.split_k_spec.handoff_ratio,
                "within_budget": cand.split_k_spec.within_budget,
            }
            if cand.split_k_spec is not None
            else None
        )
        constexpr_out: dict[str, _JsonValue] = {k: v for k, v in cand.constexpr_params}
        entry: dict[str, _JsonValue] = {
            "candidate_id": cand.candidate_id,
            "dataflow": cand.dataflow,
            "bm": cand.bm,
            "bn": cand.bn,
            "bk": cand.bk,
            "l0_bk": cand.l0_bk,
            "l1_stages": cand.l1_stages,
            "l0_stages": cand.l0_stages,
            "split_k": cand.split_k,
            "core_mapping": cand.core_mapping,
            "panel_order": cand.panel_order,
            "epilogue_path": cand.epilogue_path,
            "constexpr_params": constexpr_out,
            "peaks": peaks_out,
            "sync_check": sync_out,
            "split_k_spec": split_k_out,
            "extra_gm_bytes": cand.extra_gm_bytes,
            "launch_count": cand.launch_count,
            "total_tiles": cand.total_tiles,
            "wave_efficiency": cand.wave_efficiency,
            "estimated_critical_path_us": cand.estimated_critical_path_us,
            "sync_cost_score": cand.sync_cost_score,
            "estimation_mode": cand.estimation_mode,
        }
        if idx < len(emitted_resource_plans):
            entry["resource_plan_path"] = str(emitted_resource_plans[idx])
        candidates_out.append(entry)

    rejections_out: list[_JsonValue] = [
        {
            "category": r.category,
            "count": r.count,
            "first_counterexample": r.first_counterexample,
        }
        for r in result.rejections
    ]
    return {
        "schema": result.schema,
        "status": result.status.value,
        "problem_digest": result.problem_digest,
        "sku": result.sku,
        "solver_rules_version": result.solver_rules_version,
        "sku_table_version": result.sku_table_version,
        "search_space_size": result.search_space_size,
        "visited_count": result.visited_count,
        "feasible_count": result.feasible_count,
        "rejections": rejections_out,
        "candidates": candidates_out,
        "reason": result.reason,
    }


__all__ = (
    "REGISTERED_TILE_CONSTEXPR_KEYS",
    "REQUIRED_TILE_MEMORY_ARENAS",
    "SOLVER_RULES_VERSION",
    "align_up",
    "ceil_div",
    "checked_byte_offset_u64",
    "cross_check_compiled_resources",
    "cross_check_resource_plan",
    "dtype_bits",
    "evaluate_dense_gemm_candidate",
    "load_tile_problem",
    "packed_matrix_bytes",
    "packed_row_bytes",
    "parse_tile_problem",
    "quant_scale_bytes",
    "solve_result_to_dict",
    "solve_tile_problem",
    "validate_constexpr_params",
    "verify_sync_lifecycle",
    "write_candidate_resource_plans",
)
