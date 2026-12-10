# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped matrix and gated-quantization physics.

[Role] Schedule grouped Cube panels and their vector epilogues.
[Invariants] Preserve active expert banks, packed scales and published tensor bytes.
[Timeouts & Locks] Construct immutable schedules synchronously in memory.
[Side-Effect Policy] Read typed hardware and ABI bindings only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, log2
from numbers import Integral
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    StridedColdSurfacePoint,
    parse_dtype_code,
)
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    ScalePlane,
    ScalePlaneKind,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, invocation_tensor_scale_demand
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import (
    vector_program_ub_peak,
    vector_term_stages,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.common import inclusion_probability as _common_inclusion_probability
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.operators import operator_choice

_SOURCE_M_WINDOW_TILES = 4
_CATLASS_SWIZZLE_TILES = 3


@dataclass(frozen=True)
class Bf16Tile:
    m: int
    n: int
    k: int
    l1_k: int

    @property
    def buffers(self) -> dict[str, int]:
        return {"l1": 2 * (self.m + self.n) * self.l1_k * 2,
                "l0a": 2 * self.m * self.k * 2,
                "l0b": 2 * self.n * self.k * 2,
                "l0c": self.m * self.n * _ACCUMULATOR_BYTES}


def owner_tiles(rows: tuple[int, ...], n: int, tile: Bf16Tile, cores: int) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    owners: list[list[tuple[int, int, int]]] = [[] for _ in range(cores)]
    cursor = 0
    for bank, m in enumerate(rows):
        # Source ASWT uses M-window=4 and reverses N on alternate windows.
        nm, nn = ceil(m / tile.m), ceil(n / tile.n)
        if not nm:
            continue
        main = min(_SOURCE_M_WINDOW_TILES, nm)
        last_window = nm // main - 1
        for window in range(last_window + 1):
            start = window * main
            end = nm if window == last_window else start + main
            for ni0 in range(nn):
                ni = nn - 1 - ni0 if window % 2 else ni0
                for mi in range(start, end):
                    owners[cursor % cores].append((bank, min(tile.m, m - mi * tile.m),
                                                  min(tile.n, n - ni * tile.n)))
                    cursor += 1
    return tuple(tuple(value) for value in owners)


def catlass_owner_tiles(
    rows: tuple[int, ...], n: int, tile: Bf16Tile, cores: int,
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Walk the three-tile Catlass swizzle and carry the owner across banks."""
    owners: list[list[tuple[int, int, int]]] = [[] for _ in range(cores)]
    cursor = 0
    m_first = sum(rows) >= len(rows) * n
    nn = ceil(n / tile.n)
    for bank, m in enumerate(rows):
        nm = ceil(m / tile.m)
        stripe_axis, cross_axis = (nm, nn) if m_first else (nn, nm)
        for stripe, start in enumerate(range(0, stripe_axis, _CATLASS_SWIZZLE_TILES)):
            cross = range(cross_axis - 1, -1, -1) if stripe % 2 else range(cross_axis)
            for j in cross:
                for i in range(start, min(start + _CATLASS_SWIZZLE_TILES, stripe_axis)):
                    mi, ni = (i, j) if m_first else (j, i)
                    owners[cursor].append((bank, min(tile.m, m - mi * tile.m),
                                           min(tile.n, n - ni * tile.n)))
                    cursor = (cursor + 1) % cores
    return tuple(tuple(tiles) for tiles in owners)


def _row_count(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, Integral)) or int(value) < minimum:
        raise ModelingError(f"grouped_moe_invalid_{name}:{value!r}")
    return int(value)


def normalize_group_rows(
    group_rows: Iterable[int], *, cumulative: bool = False, expected_total: int | None = None,
) -> tuple[tuple[int, int], ...]:
    if type(cumulative) is not bool:
        raise ModelingError("grouped_moe_cumulative_flag_required")
    counts, offset = [], 0
    for value in group_rows:
        value = _row_count(value, "group_rows")
        end = value if cumulative else offset + value
        if end < offset:
            raise ModelingError("grouped_moe_group_ends_not_monotone")
        counts.append((offset, end - offset))
        offset = end
    if expected_total is not None and offset != _row_count(expected_total, "expected_total"):
        raise ModelingError(f"grouped_moe_group_total_mismatch:{offset}:{expected_total}")
    return tuple(counts)


def zipf_active_experts(experts: int, assignments: float, tokens: int) -> float:
    """Expected occupancy with harmonic per-token inclusion weights.

    Saturate each expert's inclusion probability at one and redistribute the
    remaining mass so a token contributes at most one row to any expert.
    Tokens are independent; choices within a token need not be independent.
    """
    if not experts or assignments <= 0 or tokens <= 0:
        return 0.0
    mass = assignments / tokens
    if mass >= experts:
        return float(experts)
    remaining = math.fsum(1 / rank for rank in range(1, experts + 1))
    for rank in range(1, experts + 1):
        scale = mass / remaining
        if scale <= rank:
            return rank - 1 + math.fsum(
                _common_inclusion_probability(float(tokens), scale / index)
                for index in range(rank, experts + 1)
            )
        mass -= 1
        remaining -= 1 / rank
    return float(experts)


_FUSION = "gmm_swiglu_quant_fusion"
_FUSED_SYMBOLS = frozenset({
    "GroupedMatmulSwigluQuant", "GroupedMatmulSwigluQuantV2",
    cann_symbols.GroupedMatmulSwigluQuant, cann_symbols.GroupedMatmulSwigluQuantWeightNZ,
    cann_symbols.GroupedMatmulSwigluQuantV2, cann_symbols.GroupedMatmulSwigluQuantWeightNzV2,
})
GROUPED_SWIGLU_IMPLEMENTATIONS = _FUSED_SYMBOLS | {"grouped_matmul_swiglu_quant_v2"}
GROUPED_SITU_IMPLEMENTATION = "GroupedMatmulSituQuant"
_DEQUANT_SYMBOLS = frozenset({"DequantSwigluQuant", cann_symbols.DequantSwigluQuant})
DEQUANT_SWIGLU_IMPLEMENTATIONS = _DEQUANT_SYMBOLS | {"ascend_grouped_int32_dequant_swiglu"}
_MX_BITS = MappingProxyType({"mxfp4": 4, "mxfp8": 8})
_DTYPES = MappingProxyType({"w8a8": "int8", "w4a8": "int8", "fp8": "fp8_e4m3", "fp4": "fp4_e2m1",
           "fp8_e4m3fn": "fp8_e4m3", "mx_fp4": "mxfp4", "mx_fp8": "mxfp8",
           "mxfp4_e2m1": "mxfp4", "mxfp8_e4m3": "mxfp8"})
_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)
_SUPPORTED_ABIS = MappingProxyType({
    "grouped_gemm": frozenset({
        cann_symbols.GroupedMatmul, cann_symbols.GroupedMatmulV4, cann_symbols.GroupedMatmulV5, cann_symbols.GroupedMatmulWeightNz,
    }),
    "catlass_grouped_gemm_bf16": frozenset({"catlass::gemm::BlockMmad"}),
    GROUPED_SITU_IMPLEMENTATION: frozenset({"_C_ascend.grouped_matmul_situ_quant_weight_nz", GROUPED_SITU_IMPLEMENTATION}),
    **dict.fromkeys(GROUPED_SWIGLU_IMPLEMENTATIONS, _FUSED_SYMBOLS),
    **dict.fromkeys(DEQUANT_SWIGLU_IMPLEMENTATIONS, _DEQUANT_SYMBOLS),
})
_MX_SCALE_BLOCK = 32
_ACCUMULATOR_BYTES = 4
_GROUP_OFFSET_OPS = 3  # A, B and C offsets per live group.
_INT4_UNPACK_OPS_PER_BYTE = 3
_LEGACY_TILE_M = 128
_HALF_TILE_M = 256
_ANTIQ_TILE_M_WITH_BIAS = 240
_A5_HALF_L0_TILE_K = 64
_ANTIQ_M_RESPLIT = 4
_L1_PANEL_K = 256
_PING_PONG_SLOTS = 2
_CUBE_TILE_N = 256
_CUBE_FRACTAL_MN = 16
_TILE_OFFSET_OPS = 3  # Output tile A, B and C coordinates.
_ANTIQ_REGISTER_BYTES = 256
_DEFAULT_ANTIQ_GROUP_K = 32
_FP32_BYTES = 4
_EPILOGUE_VECTOR_LANES = 16
_EPILOGUE_FRAGMENT_BYTES_PER_LANE = 12  # FP32 gate, value and output.
_MAX_PANEL_PIPELINE_BATCHES = 32  # Bound replay stages independently of bank size.
_NZ_LAYOUTS = frozenset({"NZ", "FRACTAL_NZ", "FRACTAL_NZ_C0_16", "FRACTAL_NZ_C0_32"})


def _ceildiv(value: int, block: int) -> int:
    return (value + block - 1) // block


def _align(value: int, block: int) -> int:
    return _ceildiv(value, block) * block


def _dtype(value: str) -> str:
    return _DTYPES.get(value, canonical_format(value))


def _weight_dtype(value: str) -> str:
    return "int4" if value in {"w4a8", "w4a16"} else _dtype(value)


def _bits(dtype: str) -> int:
    return _MX_BITS[dtype] if dtype in _MX_BITS else int(8 * dtype_bytes(dtype))


def _row_bytes(columns: int, bits: int) -> int:
    return _ceildiv(columns * bits, 8)


def _groups(op: PhysicalKernelOp, spec: MatrixKernelSpec, group: GroupedMatrixParams) -> tuple[tuple[int, ...], int]:
    routing = group.routing.value if group.routing.present else None
    cohort_tokens = (routing.valid_tokens if routing is not None and routing.valid_tokens > 0
                     else group.routing_valid_tokens)
    rows = group.group_rows or (routing.per_expert_token_counts if routing is not None else ())
    if group.group_list:
        match group.group_list_type:
            case "cumsum":
                ends = group.group_list
                counts = tuple(b - a for a, b in zip((0, *ends[:-1]), ends, strict=True))
            case "count":
                counts = group.group_list
            case "key_value":
                if len(group.group_list) % 2:
                    raise ValueError("grouped_matrix_incomplete_key_value_list")
                keys = group.group_list[::2]
                values = group.group_list[1::2]
                if min(keys) < 0 or any(a >= b for a, b in zip(keys[:-1], keys[1:], strict=True)):
                    raise ValueError("grouped_matrix_invalid_expert_keys")
                values_by_key = dict(zip(keys, values, strict=True))
                counts = tuple(values_by_key.get(i, 0) for i in range(max(len(rows), keys[-1] + 1)))
            case _:
                raise ValueError("grouped_matrix_unexpected_group_list")
        if rows and rows != counts:
            raise ValueError("grouped_matrix_group_list_routing_mismatch")
        rows = counts
    if not rows and group.group_list_type == "none":
        # The weight port carries the rounded occupancy and the full bank extent.
        banks = declared_banks = 1
        for port in op.input_ports:
            shape = port.logical_shape
            if (len(shape) == 3 and not port.producer_op_id and len(port.physical_shape) >= 3
                    and ((shape[1] == spec.n and shape[2] == spec.k)
                         or (shape[1] == spec.k and shape[2] == spec.n))):
                physical = max(shape[0], port.physical_shape[0])
                if shape[0] > banks or (shape[0] == banks and physical > declared_banks):
                    banks = shape[0]
                    declared_banks = physical
        declared_banks = max(banks, declared_banks)
        if cohort_tokens <= 0:
            # Without cohort geometry, each assignment could come from a different token.
            cohort_tokens = max(1, spec.m)
        minimum = min(declared_banks, _ceildiv(spec.m, cohort_tokens))
        if op.implicit_weight_scale_bytes or any(port.port_name == "weight" and port.scale_bytes for port in op.input_ports):
            banks = max(minimum, banks)
        elif declared_banks > 1 and spec.m > 0:
            expected = zipf_active_experts(declared_banks, spec.m, cohort_tokens)
            banks = max(minimum, round(expected))
        per_bank, tail = divmod(spec.m, banks)
        rows = (per_bank + 1,) * tail + (per_bank,) * (banks - tail) + (0,) * (declared_banks - banks)
        return rows, minimum
    if not rows and spec.m:
        raise ValueError("grouped_matrix_requires_expert_rows")
    allocated = group.allocated_rows or spec.padded_m or spec.m
    if any(row < 0 for row in rows) or sum(rows) > allocated:
        raise ValueError("grouped_matrix_invalid_expert_rows")
    if routing is not None and rows != routing.per_expert_token_counts:
        raise ValueError("grouped_matrix_routing_mismatch")
    active = sum(row > 0 for row in rows)
    if group.group_list or routing is None or not active:
        return rows, active
    # Hub lowering carries the realization basis in the contract ID.
    basis = routing.contract_id.rpartition(":")[0].rpartition(":")[2]
    if routing.routing_policy == "source_force_eplb" or basis in {
        "declared_integer_counts", "forced_balanced_integer_counts", "explicit_token_routing_integer",
    }:
        return rows, active
    if cohort_tokens > 0:
        return rows, min(active, _ceildiv(sum(rows), cohort_tokens))
    if routing.ep_world_size == 1:
        return rows, min(active, max(1, routing.top_k))
    if routing.drop_pad_mode == "dropless" and routing.top_k > 0:
        # Every token contributes top_k assignments across the EP group.
        tokens = _ceildiv(routing.global_routed_tokens, routing.top_k)
        return rows, min(active, _ceildiv(sum(rows), max(1, tokens)))
    return rows, 1


def _scale_row(width: int, group_size: int, scale_dtype: str, *, mx: bool, paired: bool = True) -> int:
    if mx:
        groups = _ceildiv(width, _MX_SCALE_BLOCK)
        return _align(groups, 2) if paired else groups
    if group_size:
        if not scale_dtype:
            raise ValueError("grouped_matrix_requires_scale_dtype")
        return _ceildiv(width, group_size) * _row_bytes(1, _bits(scale_dtype))
    return 0


def _operand_bytes(rows: int, columns: int, dtype: str, *, nz: bool, transpose: bool) -> int:
    bits = _bits(dtype)
    if nz:
        outer, inner = (rows, columns) if transpose else (columns, rows)
        return _align(outer, 16) * _row_bytes(_align(inner, 256 // bits), bits)
    return rows * _row_bytes(columns, bits) if transpose else columns * _row_bytes(rows, bits)


@dataclass(frozen=True, slots=True)
class _MatrixWork:
    issued: int
    useful: int
    owner_issued: int
    activation_bytes: int
    weight_bytes: int
    weight_param_bytes: int
    compulsory_weight_per_expert: int
    activation_hits: int
    weight_hits: int
    mte1_bytes: int
    l1: int
    l0a: int
    l0b: int
    l0c: int
    panel_waves: int
    active_owners: int
    owner_load_bytes: int
    owner_tiles: int
    l0_steps_per_tile: int
    panel_k: int
    weight_tile_n: int
    dequant_ops: int = 0
    dequant_bytes: int = 0
    dequant_ub_bytes: int = 0
    dequant_register_work: tuple[PipeWorkTerm, ...] = ()
    activation_scale_bytes: int = 0
    activation_scale_hits: int = 0
    weight_scale_bytes: int = 0
    weight_offset_bytes: int = 0
    bias_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _Antiquant:
    group_size: int
    scale_dtype: str
    offset_dtype: str = ""


def _weight_antiquant(op: PhysicalKernelOp, spec: MatrixKernelSpec, epilogue: MxQuantEpilogueParams) -> _Antiquant:
    scale = next((port for port in op.input_ports if port.port_name in {"antiquant_scale", "weight_scale"}), None)
    offset = next((port for port in op.input_ports if port.port_name in {"antiquant_offset", "weight_zero_point"}), None)
    weight = next((port for port in op.input_ports if port.port_name in {"weight", "weights"}), None)
    group_size = epilogue.weight_scale_group_size or (scale.scale_group_size if scale else 0)
    if scale and not group_size and len(scale.logical_shape) == 3 and scale.logical_shape[-1] == spec.n:
        groups = scale.logical_shape[-2]
        if groups > 1 and spec.k % groups == 0:
            group_size = spec.k // groups
    if weight and not group_size:
        group_size = weight.scale_group_size
    scale_dtype = epilogue.weight_scale_dtype or spec.weight_scale_format or (
        scale.dtype if scale else weight.scale_dtype if weight else "")
    if not scale_dtype and not op.input_ports and not spec.mx_quant.present:
        # Shape-only A16W4 replay assumes the group-32 scale plane used by
        # the CANN ND KN example across layouts. A single group is per-channel.
        group_size = _DEFAULT_ANTIQ_GROUP_K if spec.k > _DEFAULT_ANTIQ_GROUP_K else 0
        scale_dtype = spec.dtype_a
    return _Antiquant(group_size, scale_dtype, offset.dtype if offset else "")


def _antiquant_register_work(
    spec: MatrixKernelSpec, antiquant: _Antiquant, reloads: int, *, nz: bool,
) -> tuple[PipeWorkTerm, ...]:
    lanes = _ANTIQ_REGISTER_BYTES // _row_bytes(1, _bits(_dtype(spec.dtype_a)))
    planes = 1 + bool(antiquant.offset_dtype)
    selects = 0
    if not nz and spec.transpose_b:
        fragments = spec.n * _ceildiv(spec.k, lanes) * reloads
        param_loads = spec.n * reloads * planes * _ceildiv(spec.k, _L1_PANEL_K)
        if antiquant.group_size:
            # ND NK reads and selects [G, N] broadcasts into a K register.
            groups_per_register = max(1, lanes // antiquant.group_size)
            param_loads = fragments * planes * groups_per_register
            selects = fragments * planes * (groups_per_register - 1)
    elif nz:
        # NZ expands and broadcasts one fractal channel block at a time.
        n_blocks = _ceildiv(spec.n, _CUBE_FRACTAL_MN) * reloads
        k = _align(spec.k, _CUBE_FRACTAL_MN)
        fragments = n_blocks * _ceildiv(k * _CUBE_FRACTAL_MN, lanes)
        param_loads = n_blocks * planes * _ceildiv(k, antiquant.group_size or _L1_PANEL_K)
        if antiquant.group_size and spec.transpose_b:
            # Transposed NZ broadcasts one parameter per half fractal.
            param_loads = fragments * planes
    else:
        n_fragments = _ceildiv(spec.n, lanes) * reloads
        fragments = n_fragments * spec.k
        param_loads = n_fragments * planes * _ceildiv(spec.k, antiquant.group_size or _L1_PANEL_K)
    loads = fragments + param_loads
    arithmetic = fragments * (2 + bool(antiquant.offset_dtype))
    return (
        # PIPE_V issues casts, arithmetic and selects. UB instructions
        # have their own load and store service limits.
        PipeWorkTerm("pipe_v_issue", arithmetic + selects, "instructions"),
        PipeWorkTerm("reg_ub_accesses", loads, "instructions"),
        PipeWorkTerm("reg_ub_stores", fragments, "instructions"),
    )


def _antiquant_tile_m(rows: int, base: int) -> int:
    # The basic-block controller balances medium expert tails across two or
    # four M tiles. These are logical splits, before each MAD rounds to a fractal.
    if base < rows < base * _ANTIQ_M_RESPLIT:
        return _ceildiv(rows, _PING_PONG_SLOTS if rows <= base * _PING_PONG_SLOTS else _ANTIQ_M_RESPLIT)
    return base


def _matrix_work(spec: MatrixKernelSpec, group: GroupedMatrixParams, rows: tuple[int, ...],
                 arch: DieMicroarchSpec, compute: str,
                 epilogue: MxQuantEpilogueParams, available_cores: int, *, has_l2: bool,
                 half_ping_pong: bool, catlass: bool, warm_weights: bool, antiquant: _Antiquant,
                 scale_bank_bytes: Slot[int] = EMPTY_SLOT) -> _MatrixWork:
    """[Cohesive-Pipeline] Price panel traffic and issue on each Cube owner."""
    a = _dtype(spec.dtype_a)
    b = _weight_dtype(spec.dtype_b)
    a_bits, b_bits = _bits(a), _bits(b)
    fractal_k = 256 // _bits(compute)
    unpack_weight = b == "int4" and a in {"bf16", "fp16"}
    native_antiquant = unpack_weight and arch.has_ub_to_l1
    # The ND basic-block controller uses smaller N tiles for narrow problems.
    # NZ uses the separate resplit family, and explicit tiling takes precedence.
    antiquant_basic = native_antiquant and spec.layout_b == "ND"
    default_m = _HALF_TILE_M if half_ping_pong or native_antiquant else _LEGACY_TILE_M
    if antiquant_basic and spec.has_bias:
        default_m = _ANTIQ_TILE_M_WITH_BIAS
    default_n = _CUBE_TILE_N
    if antiquant_basic and spec.n < default_n * available_cores:
        default_n //= _PING_PONG_SLOTS
    tile_m = min(_align(spec.tile_m or group.base_m or default_m, 16), _align(max(rows), 16))
    tile_n = min(_align(spec.tile_n or group.base_n or default_n, 16), _align(spec.n, 16))
    tile_m = min(tile_m, arch.l0c_bytes // (64 * 4) * 16)
    tile_n = min(tile_n, arch.l0c_bytes // (tile_m * _ACCUMULATOR_BYTES * 16) * 16)
    a_cube_bits = a_bits
    b_cube_bits = _bits(compute) if unpack_weight or epilogue.dequant_before_compute else b_bits
    l0_slots = _PING_PONG_SLOTS if half_ping_pong or native_antiquant else 1
    k_limit = min(arch.l0a_bytes * 8 // (l0_slots * tile_m * a_cube_bits),
                  arch.l0b_bytes * 8 // (l0_slots * tile_n * b_cube_bits))
    requested_k = spec.tile_k or (_A5_HALF_L0_TILE_K if (catlass and half_ping_pong) or native_antiquant else
                                  epilogue.l1_k_tile or _L1_PANEL_K)
    tile_k = min(_align(requested_k, fractal_k),
                 k_limit // fractal_k * fractal_k, _align(spec.k, fractal_k))
    if tile_k == 0:
        raise ValueError("grouped_matrix_tile_exceeds_l0_capacity")
    l0a = tile_m * _row_bytes(tile_k, a_cube_bits)
    l0b = tile_n * _row_bytes(tile_k, b_cube_bits)
    a_mx = a in _MX_BITS or epilogue.act_mx_scaled
    b_mx = b in _MX_BITS or epilogue.weight_mx_scaled
    a_paired = epilogue.act_mx_padded or (
        not epilogue.compact_scale_pack and spec.activation_scale_pack not in {"compact", "pack1"}
    )
    b_paired = epilogue.weight_mx_padded or (
        not epilogue.compact_scale_pack and spec.weight_scale_pack not in {"compact", "pack1"}
    )
    a_scale = _scale_row(spec.k, epilogue.activation_scale_group_size, spec.activation_scale_format,
                         mx=a_mx, paired=a_paired)
    scale_group, weight_scale_format, offset_dtype = antiquant.group_size, antiquant.scale_dtype, antiquant.offset_dtype
    b_scale = _scale_row(spec.k, scale_group, weight_scale_format, mx=b_mx, paired=b_paired)
    if not a_scale and spec.activation_scale_format:
        a_scale = _row_bytes(1, _bits(spec.activation_scale_format))
    if not b_scale and weight_scale_format:
        b_scale = _row_bytes(1, _bits(weight_scale_format))
    offset_elem = _row_bytes(1, _bits(offset_dtype)) if offset_dtype else 0
    b_offset = offset_elem * _ceildiv(spec.k, scale_group or spec.k)
    active = tuple(r for r in rows if r)
    weight_payload = _operand_bytes(spec.n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS,
                                    transpose=spec.transpose_b)
    scale_bank = scale_bank_bytes.value_or(spec.n * b_scale)
    weight_params = scale_bank + spec.n * (b_offset + _FP32_BYTES * spec.has_bias)
    weight = weight_payload + weight_params
    activation = tuple(_operand_bytes(r, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                      transpose=not spec.transpose_a) + r * a_scale for r in active)
    per_expert_m = tuple(_antiquant_tile_m(r, tile_m) if antiquant_basic and not (spec.tile_m or group.base_m)
                         else tile_m for r in active)
    m_tiles = tuple(_ceildiv(r, base) for r, base in zip(active, per_expert_m, strict=True))
    n_tiles = _ceildiv(spec.n, tile_n)
    issued_m = sum(
        (count - 1) * _align(base, _CUBE_FRACTAL_MN) + _align(r - (count - 1) * base, _CUBE_FRACTAL_MN)
        for r, base, count in zip(active, per_expert_m, m_tiles, strict=True)
    )
    issued_n = _align(spec.n, 16)
    issued_k = _align(spec.k, fractal_k)
    if spec.split_k > 1:
        raise ValueError("grouped_matrix_split_k_requires_partial_output_contract")
    # Assign each expert's M/N tiles to successive AIC owners. The final wave
    # can be partial, and each expert's tail has its own fractal padding.
    owner_flops = [0] * available_cores
    owner_load_bytes = 0
    if half_ping_pong:
        tile = Bf16Tile(tile_m, tile_n, tile_k, 0)
        owners = (catlass_owner_tiles(rows, spec.n, tile, available_cores) if catlass else
                  owner_tiles(rows, spec.n, tile, available_cores))
        for owner, tiles in enumerate(owners):
            owner_flops[owner] = sum(2 * _align(m, _CUBE_FRACTAL_MN) * _align(n, _CUBE_FRACTAL_MN) * issued_k
                                    for _, m, n in tiles)
            owner_load_bytes = max(owner_load_bytes, sum(
                _operand_bytes(m, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS, transpose=not spec.transpose_a)
                + _operand_bytes(n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS, transpose=spec.transpose_b)
                + m * a_scale + n * (b_scale + b_offset + _FP32_BYTES * spec.has_bias)
                for _, m, n in tiles
            ))
    else:
        owner = 0
        owner_load = [0] * available_cores
        half = a == b == compute and compute in {"bf16", "fp16"}
        for r, base in zip(active, per_expert_m, strict=True):
            for m_start in range(0, r, base):
                m = min(r - m_start, base)
                m_block = _align(m, _CUBE_FRACTAL_MN)
                a_tile = _operand_bytes(m, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                        transpose=not spec.transpose_a) if half else 0
                for n_start in range(0, spec.n, tile_n):
                    n = min(spec.n - n_start, tile_n)
                    n_block = _align(n, _CUBE_FRACTAL_MN)
                    owner_flops[owner] += 2 * m_block * n_block * issued_k
                    if half:
                        owner_load[owner] += a_tile + _operand_bytes(
                            n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS, transpose=spec.transpose_b,
                        ) + m * a_scale + n * (b_scale + b_offset + _FP32_BYTES * spec.has_bias)
                    owner = (owner + 1) % available_cores
        owner_load_bytes = max(owner_load)
    # A panel can be shared only while the active expert's working set fits in L2.
    a_hits = b_hits = a_scale_hits = 0
    if has_l2:
        capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
        cacheable_b = weight
        if half_ping_pong or native_antiquant:
            # Owners walking the same M strip reload A across N tiles. A
            # bypassed B panel does not evict A, even if the full expert is large.
            cacheable_b = 0 if spec.l2_weight_cache_disable else weight
            for r, base, a_bytes in zip(active, per_expert_m, activation, strict=True):
                strip = min(base, r)
                strip_bytes = (_operand_bytes(strip, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                              transpose=not spec.transpose_a) + strip * a_scale)
                if strip_bytes + cacheable_b <= capacity:
                    a_hits += a_bytes * (n_tiles - 1)
                    a_scale_hits += r * a_scale * (n_tiles - 1)
        else:
            for r, a_bytes in zip(active, activation, strict=True):
                if cacheable_b + a_bytes <= capacity:
                    a_hits += a_bytes * (n_tiles - 1)
                    a_scale_hits += r * a_scale * (n_tiles - 1)
        b_hits = sum(weight * (tiles - 1) for tiles, a_bytes in zip(m_tiles, activation, strict=True)
                     if not spec.l2_weight_cache_disable and weight + a_bytes <= capacity)
        # A caller-bound warm bank can be read repeatedly without HBM when the
        # entire touched footprint fits. Streaming larger banks still miss.
        if warm_weights:
            output_bytes = sum(active) * _row_bytes(spec.n, _bits(spec.output_dtype))
            footprint = len(active) * weight + sum(activation) + output_bytes
            if footprint <= arch.l2_bytes:
                b_hits = weight * sum(m_tiles)
    weight_reloads = sum(m_tiles)
    a_scale_cube = _scale_row(issued_k, 0, "", mx=a_mx)
    b_scale_cube = _scale_row(issued_k, 0, "", mx=b_mx)
    dequant_ops = dequant_bytes = dequant_ub_bytes = 0
    register_work: tuple[PipeWorkTerm, ...] = ()
    panel_k = tile_k
    if l0_slots > 1:
        l1_k_limit = arch.l1_bytes * 8 // (l0_slots * (tile_m * a_cube_bits + tile_n * b_cube_bits))
        panel_k = min(_align(epilogue.l1_k_tile or _L1_PANEL_K, fractal_k),
                      l1_k_limit // fractal_k * fractal_k, issued_k)
    # The payload-only K limit is an upper bound. Reserve the expanded,
    # paired MX scale rows for each resident panel as well.
    while panel_k:
        scale_tile_bytes = (tile_m * _scale_row(panel_k, 0, "", mx=a_mx)
                            + tile_n * _scale_row(panel_k, 0, "", mx=b_mx))
        l1 = l0_slots * (tile_m * _row_bytes(panel_k, a_cube_bits)
                         + tile_n * _row_bytes(panel_k, b_cube_bits) + scale_tile_bytes)
        if l1 <= arch.l1_bytes:
            break
        panel_k -= fractal_k
    else:
        raise ValueError("grouped_matrix_panel_exceeds_l1_capacity")
    if unpack_weight:
        # Register loads unpack INT4 on newer dies. Older vector kernels
        # extract signed nibbles before converting the dtype. The offset add is optional.
        dequant_ops = (2 + bool(offset_dtype)) * spec.n * spec.k * weight_reloads
        if native_antiquant:
            register_work = _antiquant_register_work(spec, antiquant, weight_reloads, nz=spec.layout_b in _NZ_LAYOUTS)
        else:
            packed_values = (spec.n * _ceildiv(spec.k, 2) if spec.transpose_b else
                             spec.k * _ceildiv(spec.n, 2))
            dequant_ops += _INT4_UNPACK_OPS_PER_BYTE * packed_values * weight_reloads
        dequant_bytes = issued_n * _row_bytes(issued_k, b_cube_bits) * weight_reloads
        ub_n, ub_k = tile_n, panel_k
        if native_antiquant:
            # Each AIV handles half of the L1 weight panel. The split axis
            # follows the major order used by the CANN weight copy.
            group_axis_k = (spec.layout_b in _NZ_LAYOUTS) == spec.transpose_b
            if group_axis_k:
                ub_k = min(ub_k, _align(_ceildiv(ub_k, _PING_PONG_SLOTS), fractal_k))
            else:
                ub_n = min(ub_n, _align(_ceildiv(ub_n, _PING_PONG_SLOTS), _CUBE_FRACTAL_MN))
        ub_scale = (_scale_row(ub_k, scale_group, weight_scale_format, mx=b_mx, paired=b_paired)
                    if scale_group or b_mx else b_scale)
        ub_offset = offset_elem * _ceildiv(ub_k, scale_group) if scale_group else b_offset
        ub_params = ub_scale + ub_offset
        dequant_ub_bytes = _PING_PONG_SLOTS * ub_n * (_row_bytes(ub_k, b_bits)
                                                     + _row_bytes(ub_k, b_cube_bits) + ub_params)
        if dequant_ub_bytes > arch.ub_bytes - arch.simt_ub_carveout_bytes:
            raise ValueError("grouped_matrix_weight_dequant_exceeds_ub")
    output_tiles = weight_reloads * n_tiles
    owner_output_tiles = _ceildiv(output_tiles, available_cores)
    panels, tail = divmod(spec.k, panel_k)
    panel_waves = owner_output_tiles * (panels + bool(tail))
    return _MatrixWork(
        2 * issued_m * issued_n * issued_k, 2 * sum(active) * spec.n * spec.k, max(owner_flops),
        sum(activation) * n_tiles, weight * weight_reloads, weight_params * weight_reloads, weight, a_hits, b_hits,
        (issued_m * _row_bytes(issued_k, a_cube_bits) * n_tiles
         + issued_n * _row_bytes(issued_k, b_cube_bits) * weight_reloads
         + issued_m * n_tiles * a_scale_cube + issued_n * weight_reloads * b_scale_cube),
        l1, l0_slots * l0a, l0_slots * l0b,
        tile_m * tile_n * _ACCUMULATOR_BYTES, panel_waves, min(output_tiles, available_cores), owner_load_bytes,
        owner_output_tiles, panels * _ceildiv(panel_k, tile_k) + _ceildiv(tail, tile_k), panel_k, tile_n,
        dequant_ops, dequant_bytes, dequant_ub_bytes, register_work,
        sum(active) * a_scale * n_tiles, a_scale_hits, scale_bank * weight_reloads,
        spec.n * b_offset * weight_reloads, spec.n * _FP32_BYTES * spec.has_bias * weight_reloads,
    )


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


def _read(die: int, arch: DieMicroarchSpec, logical: int, hits: int = 0, *,
          vector: bool = False, bypass: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
    misses = logical - hits
    return DirectionalHbmAccess(die, "read", logical, logical, hits, misses, arch.l2_sector_bytes,
                                misses, "mte2_aiv" if vector else "mte2_aic", l2_bypass=bypass,
                                operand_port=operand_port)


def _write(die: int, arch: DieMicroarchSpec, size: int, *, vector: bool,
           operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, "write", size, size, 0, size, arch.l2_sector_bytes,
                                size, "mte3" if vector else "fixpipe", operand_port=operand_port)


def _interpolate_rate(points: list[tuple[float, float]], target: float) -> float:
    if target <= points[0][0]:
        return points[0][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if target < hi:
            fraction = (target - lo) / (hi - lo)
            return low_rate + fraction * (high_rate - low_rate)
    return points[-1][1]


def _strided_cold_rate(points: list[StridedColdSurfacePoint], row: int, stride: int) -> float:
    curves: dict[int, list[tuple[float, float]]] = {}
    for point in points:
        curves.setdefault(point.row_bytes, []).append((log2(point.stride_bytes), point.bps_p50))
    log_stride = log2(stride)
    row_rates: list[tuple[float, float]] = []
    rate = 0.0
    for width, curve in sorted(curves.items()):
        # Wider measured rows start at longer strides. Keep their clamped
        # rates at least as high as the narrower rows at the requested stride.
        rate = max(rate, _interpolate_rate(sorted(curve), log_stride))
        row_rates.append((width, rate))
    return _interpolate_rate(row_rates, row)


def _cold_antiquant_cap(
    hw: ResolvedHardwareEnv, spec: MatrixKernelSpec, matrix: _MatrixWork, antiquant: _Antiquant,
    aiv_rate: float,
) -> PipeCapTerm:
    def rate(row: int, stride: int, *, bypass: bool) -> float:
        if row >= stride:
            return aiv_rate
        surface = hw.primitive_binding.strided_cold_surface
        points = [p for p in surface if p.l2_cached != bypass]
        if not points and bypass:
            points = [p for p in surface if p.l2_cached]
        return min(aiv_rate, _strided_cold_rate(points, row, stride)) if points else aiv_rate

    weight_misses = matrix.weight_bytes - matrix.weight_hits
    param_misses = weight_misses * matrix.weight_param_bytes / matrix.weight_bytes
    packed_misses = weight_misses - param_misses
    packed_seconds = packed_misses / aiv_rate
    tile_n = matrix.weight_tile_n
    if spec.layout_b == "ND":
        if not (spec.tile_n or (spec.grouped.present and spec.grouped.value.base_n)):
            # Keep the cold copy calibrated at the narrow default N span
            # across the basic-block controller's N tile-width switch.
            tile_n = min(tile_n, _CUBE_TILE_N // _PING_PONG_SLOTS)
        # Weight DMA copies K spans for NK and N spans for KN.
        major, full = (matrix.panel_k, spec.k) if spec.transpose_b else (tile_n, spec.n)
        bits = _bits("int4")
        stride = _row_bytes(full, bits)
        bypass = spec.l2_weight_cache_disable
        packed_rate = rate(_row_bytes(major, bits), stride, bypass=bypass)
        tail = full % major if spec.transpose_b and major < full else 0
        tail_bytes = _row_bytes(tail, bits)
        tail_misses = packed_misses * tail_bytes / stride
        packed_seconds = (packed_misses - tail_misses) / packed_rate
        if tail_bytes:
            # The final K panel copies narrower rows in the transposed layout.
            packed_seconds += tail_misses / rate(tail_bytes, stride, bypass=bypass)
    param_rate = aiv_rate
    if antiquant.group_size and antiquant.scale_dtype and not (spec.mx_quant.present and spec.mx_quant.value.weight_mx_scaled):
        # Per-group scales and optional offsets use [G, N] row copies, even
        # with transposed B. Only the weight tensor gets the B cache hint.
        bits = _bits(antiquant.scale_dtype)
        group_axis_k = (spec.layout_b in _NZ_LAYOUTS) == spec.transpose_b
        width = tile_n if group_axis_k else _ceildiv(tile_n, _PING_PONG_SLOTS)
        param_rate = rate(_row_bytes(width, bits), _row_bytes(spec.n, bits), bypass=False)
    seconds = packed_seconds + param_misses / param_rate
    cold = matrix.activation_bytes - matrix.activation_hits + weight_misses
    return PipeCapTerm("hbm_r", cold / seconds / 1_000)


def _output(op: PhysicalKernelOp, spec: MatrixKernelSpec, epilogue: MxQuantEpilogueParams,
            rows: int, width: int, *, gated: bool) -> tuple[TensorPortContract, int]:
    dtype = _dtype(epilogue.epilogue_quant_dtype or ("int8" if gated else spec.output_dtype)) if gated else _dtype(spec.output_dtype)
    plane: ScalePlaneKind = epilogue.epilogue_scale_plane if gated else "none"
    if gated and plane == "none":
        plane = "e8m0_block1x32" if dtype in _MX_BITS else "per_token_fp32"
    if plane not in {"none", "per_token_fp32", "e8m0_block1x32"}:
        raise ValueError(f"grouped_moe_unsupported_output_scale_plane:{plane}")
    scale_width = 2 * _ceildiv(width, 64) if plane == "e8m0_block1x32" else int(plane == "per_token_fp32")
    scale_dtype: DTypeCode | Literal[""] = (
        DTypeCode.FP8_E8M0 if plane == "e8m0_block1x32" else DTypeCode.FP32 if scale_width else ""
    )
    scale_element_bytes = _bits(scale_dtype) // 8 if scale_width else 0
    scale_bytes = rows * scale_width * scale_element_bytes
    payload = rows * _row_bytes(width, _bits(dtype))
    allocated = max(rows, spec.padded_m, spec.grouped.value.allocated_rows if spec.grouped.present else 0)
    port = TensorPortContract(
        "output", "ND", parse_dtype_code(dtype), (rows, width), (allocated, width), payload,
        allocated * _row_bytes(width, _bits(dtype)), ScalePlane(
            plane, scale_dtype, "", (allocated, scale_width) if scale_width else (),
            allocated * scale_width * scale_element_bytes, _MX_SCALE_BLOCK if plane == "e8m0_block1x32" else 0,
        ),
        producer_op_id=op.occurrence_key[-1], producer_port_name="output", quant_already_materialized=bool(scale_width),
    )
    return port, payload + scale_bytes


def _epilogue_ops(live: int, width: int, *, mx_output: bool, scaled_inputs: bool, smooth_scale: bool) -> int:
    items = live * width
    # SiLU: negate, exp, add, divide, then multiply by the other half.
    # Quantization: abs, reduction, scale, normalize and convert the dtype.
    scale_groups = live * (2 * _ceildiv(width, 64) if mx_output else 1)
    reductions = items - (live * _ceildiv(width, _MX_SCALE_BLOCK) if mx_output else live)
    aiv_ops = 5 * items + 3 * items + reductions + scale_groups + 4 * items * scaled_inputs
    return aiv_ops + items * smooth_scale


@dataclass(frozen=True, slots=True)
class GroupedMoeKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        match op.spec:
            case MatrixKernelSpec(grouped=Slot(entries=(GroupedMatrixParams() as group,))) as spec:
                return _program(op, hw, spec, group)
            case _:
                raise ValueError("grouped_moe_requires_grouped_matrix_spec")


def _panel_pipeline(
    pipes: tuple[LeafStageSpec, ...], batches: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Replay panel cohorts with ordered pipes and bounded producer buffers."""
    stages = []
    edges: list[SyncEdge] = []
    panel_ids: list[tuple[str, ...]] = []
    for batch in range(batches):
        def share(amount: float, batch: int = batch) -> float:
            return amount * (batch + 1) // batches - amount * batch // batches

        def access_share(access: DirectionalHbmAccess) -> DirectionalHbmAccess:
            hit, miss = int(share(access.hit_bytes)), int(share(access.miss_bytes))
            return replace(access, logical_bytes=hit + miss, aligned_bytes=hit + miss,
                           hit_bytes=hit, miss_bytes=miss, dram_service_bytes=miss)

        ids = tuple(pipe.stage_id if batch == 0 else f"{pipe.stage_id}_{batch}" for pipe in pipes[:-1])
        ids += (pipes[-1].stage_id if batch == batches - 1 else f"{pipes[-1].stage_id}_{batch}",)
        for name, pipe in zip(ids, pipes, strict=True):
            work = pipe.work
            stages.append(replace(pipe, stage_id=name, latency_ms=pipe.latency_ms / batches,
                                  work=ResourceWorkTerms(
                                      aic_flops=tuple((dtype, share(ops)) for dtype, ops in work.aic_flops),
                                      aiv_ops_by_dtype=tuple((dtype, share(ops)) for dtype, ops in work.aiv_ops_by_dtype),
                                      mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                                      extended=tuple(replace(term, amount=share(term.amount)) for term in work.extended),
                                  ), hbm_accesses=tuple(map(access_share, pipe.hbm_accesses))))
        edges.extend(SyncEdge(src, dst) for src, dst in pairwise(ids))
        if panel_ids:
            edges.extend(SyncEdge(src, dst) for src, dst in zip(panel_ids[-1], ids, strict=True))
        if batch >= _PING_PONG_SLOTS:
            edges.extend(SyncEdge(src, dst) for src, dst in zip(
                panel_ids[-_PING_PONG_SLOTS][1:], ids[:-1], strict=True))
        panel_ids.append(ids)
    return tuple(stages), tuple(edges)


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MatrixKernelSpec,
             group: GroupedMatrixParams) -> LeafExecutionProgram:
    """[Cohesive-Pipeline] Bind the group list, panel schedule and output publication."""
    if not hw.microarch.present:
        raise ValueError("grouped_moe_requires_microarchitecture")
    arch = hw.microarch.value
    abi = op.validate_executable_abi()
    symbols = _SUPPORTED_ABIS.get(abi.implementation_id)
    if symbols is None:
        raise ValueError(f"grouped_moe_unregistered_implementation:{abi.implementation_id}")
    if abi.aclnn_symbol not in symbols:
        raise ValueError(f"grouped_moe_unsupported_abi_symbol:{abi.aclnn_symbol}")
    die = op.occurrence_key[2]
    situ = abi.implementation_id == GROUPED_SITU_IMPLEMENTATION
    fused = abi.implementation_id in GROUPED_SWIGLU_IMPLEMENTATIONS or situ
    dequant = spec.variant == "dequant_swiglu_quant"
    if dequant != (abi.implementation_id in DEQUANT_SWIGLU_IMPLEMENTATIONS):
        raise ValueError("grouped_moe_dequant_abi_variant_mismatch")
    gated = fused or dequant
    if _FUSION in abi.active_feature_flags and not fused:
        raise ValueError("grouped_moe_fusion_requires_fused_abi")
    if min(spec.m, spec.n, spec.k) < 0 or not spec.n or (not dequant and not spec.k):
        raise ValueError("grouped_moe_invalid_matrix_shape")
    epilogue = spec.mx_quant.value_or(MxQuantEpilogueParams())
    if op.implicit_weight_scale_bytes:
        epilogue = replace(epilogue, weight_mx_scaled=True, weight_mx_padded=True)
    if gated and (spec.n % 2 or epilogue.epilogue_activation not in {"none", "swiglu", "situ"}):
        raise ValueError("grouped_moe_swiglu_requires_paired_columns")
    algebra = op.semantics.value if op.semantics.present else None
    situ_program = algebra if isinstance(algebra, VectorSemantics) and algebra.situ.present else None
    if situ and (hw.soc_arch != "A5" or situ_program is None or epilogue.epilogue_activation != "situ"
                 or not (epilogue.act_mx_scaled and epilogue.weight_mx_scaled)):
        raise ModelingError("grouped_situ_requires_bound_mx_vector_terms")
    mx_matrix = hw.soc_arch == "A5" and epilogue.act_mx_scaled and epilogue.weight_mx_scaled
    rows, minimum_active = _groups(op, spec, group)
    live = sum(rows)
    width = spec.n // 2 if gated else spec.n
    port, output_bytes = _output(op, spec, epilogue, live, width, gated=gated)
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    capture = op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel"))
    stages: list[LeafStageSpec] = []
    stages_access: list[DirectionalHbmAccess] = []
    edges: list[SyncEdge] = []

    def append(stage: LeafStageSpec, *, serial: bool = True) -> None:
        pipes: dict[PipeName, None] = dict.fromkeys(access.copy_pipe for access in stage.hbm_accesses)
        if stage.work.mte1_bytes:
            pipes["mte1"] = None
        if stage.work.fixpipe_bytes:
            pipes["fixpipe"] = None
        if stage.work.mte3_bytes:
            pipes["mte3"] = None
        # The stage scheduler consumes die-wide service per millisecond.
        existing_caps = {term.pipe for term in stage.caps}
        caps = tuple(PipeCapTerm(pipe, arch.chip_pipe_rate(pipe) / 1_000, rate_scope="chip_total")
                     for pipe in pipes if pipe not in existing_caps)
        if stages and serial:
            edges.append(SyncEdge(stages[-1].stage_id, stage.stage_id))
        stages.append(replace(stage, caps=(*stage.caps, *caps)))
        stages_access.extend(stage.hbm_accesses)

    matrix = None
    issued: tuple[tuple[ComputePrecision, float], ...] = ()
    useful: tuple[tuple[ComputePrecision, float], ...] = ()
    fixpipe = mte1 = ub = 0
    vector_ops: list[tuple[ComputePrecision, float]] = []
    dequant_workspace = 0
    register_work: tuple[PipeWorkTerm, ...] = ()
    cube_us = epilogue_us = 0.0
    accumulator = live * spec.n * _ACCUMULATOR_BYTES
    inputs = op.input_ports
    activation_port = _operand_port(inputs, "activation", "x", "input", "x1", "payload", "expanded_x", "output")
    weight_port = _operand_port(inputs, "weight", "weights", "x2", "w")
    activation_scale = _operand_port(inputs, "activation_scale", "activation_scales", "per_token_scale", "x_scale", "scale_x")
    weight_scale = _operand_port(inputs, "antiquant_scale", "weight_scale", "scale", "scale_weight", "dequant_scale")
    weight_offset = _operand_port(inputs, "antiquant_offset", "weight_zero_point", "offset")
    bias_port = _operand_port(inputs, "bias", "biases")
    output_port = _operand_port(op.output_ports, "output", "y", "out", "y1")
    output_scale = _operand_port(op.output_ports, "output_scale", "out_scale", "scale_out", "scale", "activation_scales")
    if not output_port.present and len(op.output_ports) == 1:
        output_port = Slot.of(PortName(op.output_ports[0].port_name))
    active_groups = sum(row > 0 for row in rows)
    scale_bank_bytes: Slot[int] = EMPTY_SLOT
    if active_groups and not weight_scale.present:
        weight = next((port for port in inputs if port.port_name == "weight"), None)
        bound_scale = invocation_tensor_scale_demand(spec, weight, box=(), full_shape=()) if weight is not None else EMPTY_SLOT
        scale_bytes = (bound_scale.value.required_physical_scale_bytes if bound_scale.present
                       else op.implicit_weight_scale_bytes + sum(
                           port.scale_bytes for port in inputs if port.scales.expert_banks
                       ))
        if scale_bytes:
            banks = (weight.scale_shape[0] if weight is not None and len(weight.scale_shape) >= 3
                     and bound_scale.present and not bound_scale.value.address_runs else active_groups)
            bank_bytes, tail = divmod(scale_bytes, banks)
            if tail:
                raise ModelingError("grouped_weight_scale_banks_not_uniform")
            scale_bank_bytes = Slot.of(bank_bytes)
            weight_scale = Slot.of(PortName("scale_b"))
    if (group.group_list_type != "none" or len(rows) > 1) and rows:
        entries = len(group.group_list) if group.group_list else len(rows)
        indexed = group.group_list_type == "key_value"
        group_words = entries if group.group_list or not indexed else 2 * entries
        group_entries = group_words // 2 if indexed else group_words
        # Each entry tests whether the expert has work. Cumulative lists
        # subtract their previous endpoint. Live entries form A/B/C offsets.
        scalar_ops = group_entries * (1 + (group.group_list_type == "cumsum")) + _GROUP_OFFSET_OPS * active_groups
        append(LeafStageSpec("groups", hbm_accesses=(_read(
            die, arch, group_words * 8, vector=dequant,
            operand_port=_operand_port(inputs, "group_list", "groupList", "group_index"),
        ),)))
        append(LeafStageSpec("group_tiling", latency_ms=scalar_ops * 1_000 / arch.clock_hz))
    if live and not dequant:
        precision = operator_choice(_dtype(spec.compute_dtype), _PRECISIONS)
        peak = hw.native_cube_peak_tflops(precision)
        aics = stream.aic_core_partition or tuple(range(arch.aic_count))
        antiquant = _Antiquant(epilogue.weight_scale_group_size, epilogue.weight_scale_dtype or spec.weight_scale_format)
        if _dtype(spec.dtype_a) in {"bf16", "fp16"} and _weight_dtype(spec.dtype_b) == "int4":
            antiquant = _weight_antiquant(op, spec, epilogue)
        half = not gated and precision in {"bf16", "fp16"} and _dtype(spec.dtype_a) == _dtype(spec.dtype_b) == precision
        half_ping_pong = arch.has_ub_to_l1 and half
        # Standalone library replays declare cold weights with the bypass flag.
        # Graph-bound ports instead take residency from the shared ledger.
        warm_weights = (half_ping_pong and abi.binding_origin == "caller"
                        and not op.input_ports and not spec.l2_weight_cache_disable)
        matrix = _matrix_work(spec, group, rows, arch, precision, epilogue,
                              len(aics), has_l2=hw.l2_service_bytes_per_s > 0,
                              half_ping_pong=half_ping_pong, catlass=abi.implementation_id == "catlass_grouped_gemm_bf16",
                              warm_weights=warm_weights, antiquant=antiquant, scale_bank_bytes=scale_bank_bytes)
        issued, useful = ((precision, matrix.issued),), ((precision, matrix.useful),)
        cube_us = matrix.useful / (peak * 1e6)
        mte1 = matrix.mte1_bytes
        a_bytes, a_hits = matrix.activation_bytes, matrix.activation_hits
        b_bytes, b_hits = matrix.weight_bytes, matrix.weight_hits
        params = []
        if activation_scale.present and matrix.activation_scale_bytes:
            a_bytes -= matrix.activation_scale_bytes
            a_hits -= matrix.activation_scale_hits
            params.append(_read(die, arch, matrix.activation_scale_bytes, matrix.activation_scale_hits,
                                operand_port=activation_scale))
        for operand, amount in ((weight_scale, matrix.weight_scale_bytes), (weight_offset, matrix.weight_offset_bytes),
                                (bias_port, matrix.bias_bytes)):
            if operand.present and amount:
                hits = amount * matrix.weight_hits // matrix.weight_bytes
                b_bytes -= amount
                b_hits -= hits
                params.append(_read(die, arch, amount, hits, vector=bool(matrix.dequant_ops),
                                    bypass=spec.l2_weight_cache_disable, operand_port=operand))
        load = LeafStageSpec("load", hbm_accesses=(
            _read(die, arch, a_bytes, a_hits, operand_port=activation_port),
            _read(die, arch, b_bytes, b_hits, vector=bool(matrix.dequant_ops),
                  bypass=spec.l2_weight_cache_disable, operand_port=weight_port), *params))
        copy_modes = dict(arch.service_mode_rates_per_s)
        if half_ping_pong or (matrix.dequant_ops and arch.has_ub_to_l1):
            # The controller computes addresses once per owned output tile.
            # Keep scalar dispatch separate from the independently pipelined copies.
            append(LeafStageSpec("tile_dispatch", latency_ms=matrix.owner_tiles * _TILE_OFFSET_OPS * 1_000
                                 / arch.clock_hz, stage_role="launch"))
        if matrix.owner_load_bytes:
            aic_copy_rate = arch.chip_pipe_rate("mte2_aic") / arch.aic_count
            load = replace(load, latency_ms=matrix.owner_load_bytes * 1_000 / aic_copy_rate,
                           latency_from_first_service=True)
        if matrix.dequant_ops and arch.has_ub_to_l1:
            # Packed B uses GM-to-UB while A goes straight to L1. The cube
            # waits for both, so the cold B path adds its own service ceiling.
            aiv_rate = copy_modes.get("mte2_aiv_dram")
            if aiv_rate and matrix.weight_bytes > matrix.weight_hits:
                load = replace(load, caps=(_cold_antiquant_cap(hw, spec, matrix, antiquant, aiv_rate),))
        cube_ms = matrix.owner_issued * arch.aic_count / (peak * 1e9)
        cube = LeafStageSpec("cube", ResourceWorkTerms(aic_flops=issued, mte1_bytes=mte1),
                             latency_ms=cube_ms, latency_from_first_service=True)
        pipeline: tuple[LeafStageSpec, ...] = ()
        dependencies: tuple[SyncEdge, ...] = ()
        batches = min(_MAX_PANEL_PIPELINE_BATCHES, matrix.panel_waves)
        a5_antiquant = bool(matrix.dequant_ops and arch.has_ub_to_l1)
        if half_ping_pong or a5_antiquant:
            # Each K microtile issues separate LoadData instructions for A and B.
            setup_ns = hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)
            feed_ms = 2 * matrix.l0_steps_per_tile * matrix.owner_tiles * setup_ns / 1e6
            feed = LeafStageSpec("operands_to_l0", ResourceWorkTerms(mte1_bytes=mte1), latency_ms=feed_ms)
            cube_only = replace(cube, work=ResourceWorkTerms(aic_flops=issued))
        if matrix.dequant_ops:
            unpack_dtype = operator_choice(_dtype(spec.dtype_a), _PRECISIONS)
            available_pipes = dict(arch.pipe_rates_per_s)
            register_work = tuple(term for term in matrix.dequant_register_work if term.pipe in available_pipes)
            vector_work = ResourceWorkTerms(aiv_ops_by_dtype=((unpack_dtype, matrix.dequant_ops),), extended=register_work)
            vector_ops.extend(vector_work.aiv_ops_by_dtype)
            arithmetic_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
            aiv_cores = min(matrix.active_owners * _PING_PONG_SLOTS, len(stream.aiv_core_partition) or arch.aiv_count)
            register_caps = tuple(PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(aiv_cores)) / 1_000)
                                  for term in register_work)
            unpack = LeafStageSpec("unpack_weight", vector_work,
                                   latency_ms=arithmetic_us * arch.aiv_count / aiv_cores / 1_000,
                                   latency_from_first_service=True, caps=register_caps)
            transfer_rate = copy_modes.get("mte3_ub_l1", 0.0) if arch.has_ub_to_l1 else 0.0
            if transfer_rate:
                # This copy uses the direct UB-to-L1 service. The general MTE3
                # row is calibrated for GM stores and the Hub has no separate row.
                per_aiv_rate = transfer_rate / arch.aiv_count
                flag_ns = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
                paired_ns = hw.primitive_band("P13_crosscore_sync", "mode4_intra_block_ns").value_or(0.0)
                transfer = LeafStageSpec("weight_to_l1", latency_ms=(
                    matrix.dequant_bytes * 1_000 / (per_aiv_rate * aiv_cores)
                    + matrix.panel_waves * (flag_ns + paired_ns) / 1e6))
            else:
                dequant_workspace = aiv_cores * matrix.l0b
                transfer = LeafStageSpec("stage_weight_tile", ResourceWorkTerms(mte3_bytes=matrix.dequant_bytes))
            consume = (feed, cube_only) if a5_antiquant else (cube,)
            pipeline, dependencies = _panel_pipeline((load, unpack, transfer, *consume), batches)
            ub = matrix.dequant_ub_bytes
        elif half_ping_pong:
            pipeline, dependencies = _panel_pipeline((load, feed, cube_only), batches)
        elif half and not (group.group_list or group.group_rows or group.routing.present):
            # The legacy GroupedMatmul tiler double-buffers GM-to-L1 panels.
            pipeline, dependencies = _panel_pipeline((load, cube), batches)
        if pipeline:
            for index, stage in enumerate(pipeline):
                append(stage, serial=index == 0)
            edges.extend(dependencies)
        else:
            append(load)
            append(cube)
        if fused:
            fixpipe = accumulator
            if arch.has_l0c_to_ub:
                append(LeafStageSpec("fixpipe_to_ub", ResourceWorkTerms(fixpipe_bytes=accumulator)))
            else:
                append(LeafStageSpec("fixpipe_to_gm", hbm_accesses=(_write(die, arch, accumulator, vector=False),)))
    if situ_program is not None and situ and live and matrix is not None:
        aivs = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        aiv_owners = aivs[:min(matrix.active_owners * _PING_PONG_SLOTS, live * _ceildiv(width, _MX_SCALE_BLOCK))]
        original_rows = situ_program.outputs[0][1].logical_shape[0]
        stages_for_epilogue, vector_work, epilogue_us = vector_term_stages(
            tuple(replace(term, iteration_shape=(live, *term.iteration_shape[1:]),
                          result_shape=Slot.of((live, *term.result_shape.value[1:])) if term.result_shape.present else EMPTY_SLOT)
                  if term.iteration_shape[:1] == (original_rows,) else term for term in situ_program.terms),
            hw, aiv_owners,
        )
        for stage in stages_for_epilogue:
            append(stage)
        vector_ops.extend(vector_work.aiv_ops_by_dtype)
        ub = max(ub, vector_program_ub_peak(situ_program, len(aiv_owners), arch.ub_bytes))
    elif gated and live:
        items = live * width
        epilogue_ops = _epilogue_ops(live, width, mx_output=port.scale_plane == "e8m0_block1x32",
                                     scaled_inputs=dequant or _dtype(spec.compute_dtype) == "int8",
                                     smooth_scale=epilogue.has_smooth_scale)
        read = []
        if dequant or not arch.has_l0c_to_ub:
            read.append(_read(die, arch, accumulator, vector=True, operand_port=activation_port if dequant else EMPTY_SLOT))
        if dequant:
            read.extend((
                _read(die, arch, live * _FP32_BYTES, vector=True, operand_port=activation_scale),
                _read(die, arch, active_groups * spec.n * _FP32_BYTES, vector=True, operand_port=weight_scale),
            ))
            if bias_port.present:
                read.append(_read(die, arch, active_groups * spec.n * _FP32_BYTES, vector=True, operand_port=bias_port))
        if epilogue.has_smooth_scale:
            read.append(_read(die, arch, active_groups * width * _FP32_BYTES, vector=True,
                              operand_port=_operand_port(inputs, "smooth_scale", "quant_scale")))
        if read:
            append(LeafStageSpec("load_epilogue", hbm_accesses=tuple(read)))
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", epilogue_ops),))
        vector_ops.extend(vector_work.aiv_ops_by_dtype)
        epilogue_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0)
        aiv_cores = min(live, len(stream.aiv_core_partition) or arch.aiv_count)
        sfu_ms = items * 1_000 / (sfu * aiv_cores) if sfu else 0.0
        append(LeafStageSpec("swiglu_quant", vector_work, latency_ms=max(
            sfu_ms, epilogue_us * arch.aiv_count / aiv_cores / 1_000), latency_from_first_service=True))
        ub = max(ub, min(width, _EPILOGUE_VECTOR_LANES) * _EPILOGUE_FRAGMENT_BYTES_PER_LANE)
    if output_bytes:
        separate_scale = output_bytes - port.payload_bytes if output_scale.present else 0
        writes: tuple[DirectionalHbmAccess, ...] = (_write(die, arch, output_bytes - separate_scale, vector=gated, operand_port=output_port),)
        if separate_scale:
            writes += (_write(die, arch, separate_scale, vector=gated, operand_port=output_scale),)
        store = LeafStageSpec("store", hbm_accesses=writes)
        if matrix and not gated and (mx_matrix or half_ping_pong or (matrix.dequant_ops and arch.has_ub_to_l1)):
            rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic").value_or(0.0)
            setup_ns = hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0)
            chipside = arch.chip_pipe_rate("fixpipe")
            cap = min(chipside, rate * arch.aic_count) if rate else chipside
            store = replace(store, caps=(PipeCapTerm("fixpipe", cap / 1_000),),
                            placement=(PipePlacement("fixpipe", aics[:matrix.active_owners]),),
                            latency_ms=matrix.owner_tiles * setup_ns / 1e6)
        append(store)
        if not gated:
            fixpipe = output_bytes
    hbm_read = sum(access.miss_bytes for access in stages_access if access.direction == "read")
    hbm_write = sum(access.miss_bytes for access in stages_access if access.direction == "write")
    hits = sum(access.hit_bytes for access in stages_access)
    input_bytes = live * _row_bytes(spec.n if dequant else spec.k, _bits(_dtype(spec.dtype_a)))
    weight_bytes = (min(minimum_active * matrix.compulsory_weight_per_expert,
                        matrix.weight_bytes - matrix.weight_hits) if matrix else 0)
    read_us = min(hbm_read, input_bytes + weight_bytes) / (max(arch.hbm_read_gbps, hw.hbm_peak_gbps) * 1_000)
    write_us = output_bytes / (max(arch.hbm_write_gbps, hw.hbm_peak_gbps) * 1_000)
    hbm_us = max(read_us, write_us)
    compute_us = max(cube_us, epilogue_us)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if (gated and not dequant) or (matrix and matrix.dequant_ops) else "AIV" if dequant else "AIC", capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
        primitive_manifest_sha256=hw.primitive_binding.manifest_sha256, upstream_source_ref=abi.upstream_source_ref,
    )
    work = ResourceWorkTerms(
        aic_flops=issued, aiv_ops_by_dtype=tuple(vector_ops), mte1_bytes=mte1,
        mte2_aic_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=(sum(stage.work.mte3_bytes for stage in stages)
                    + sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte3")),
        fixpipe_bytes=fixpipe, hbm_read_bytes=hbm_read,
        hbm_write_bytes=hbm_write, l2_bytes=hits, extended=register_work,
    )
    minimum = next((value for role, value in arch.invocation_floors_ms if role == "cube"), 0.0) if mx_matrix and stages else 0.0
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
        emitted_ports=(port,), stages=tuple(stages), sync_edges=tuple(edges), useful_flops=Metric.present(useful),
        floor=LowerBoundFloor(minimum_ms=minimum, provenance="hardware_invocation" if minimum else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, dequant_workspace,
                                     accumulator if fused and not arch.has_l0c_to_ub else 0),
            l1_peak_bytes=matrix.l1 if matrix else 0, l0a_peak_bytes=matrix.l0a if matrix else 0,
            l0b_peak_bytes=matrix.l0b if matrix else 0, l0c_peak_bytes=matrix.l0c if matrix else 0,
            ub_peak_bytes=ub, l2_hit_bytes=hits, l2_miss_bytes=hbm_read + hbm_write,
            hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write,
        ),
    )


_GROUPED_M_BLOCK: Final = 16
_GROUPED_N_BLOCK: Final = 32
_GROUPED_K_BLOCK: Final = 16
_GROUPED_BASE_K_ALIGNMENT: Final = 32
_GROUPED_TAIL_N_GRANULE: Final = 128


def _require_tiling_int(value: int, reason: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{reason}:{value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{reason}:{value!r}")
    return value


def _require_tiling_multiple(value: int, multiple: int, reason: str) -> int:
    if value % multiple:
        raise ValueError(f"{reason}:{value!r}")
    return value


@dataclass(frozen=True, slots=True)
class QuantGroupedTiling:
    """Caller-declared source geometry.  Host tiling is not inferred."""

    base_m: int
    base_n: int
    base_k: int
    used_cores: int

    def __post_init__(self) -> None:
        base_m = _require_tiling_int(self.base_m, "base_m_must_be_positive_int", minimum=1)
        base_n = _require_tiling_int(self.base_n, "base_n_must_be_positive_int", minimum=1)
        base_k = _require_tiling_int(self.base_k, "base_k_must_be_positive_int", minimum=1)
        _require_tiling_int(self.used_cores, "used_cores_must_be_positive_int", minimum=1)
        _require_tiling_multiple(base_m, _GROUPED_M_BLOCK, "base_m_must_be_multiple_of_16")
        _require_tiling_multiple(base_n, _GROUPED_N_BLOCK, "base_n_must_be_multiple_of_32")
        _require_tiling_multiple(base_k, _GROUPED_BASE_K_ALIGNMENT, "base_k_must_be_multiple_of_32")


@dataclass(frozen=True, slots=True)
class GroupedGemmTailSplitLegality:
    """Legality and original expert indices for a quantized grouped-GEMM tail split."""

    preserved_histogram: tuple[int, ...]
    group_count: int
    nonempty_group_count: int
    last_group_index: int
    last_nonempty_group_index: int
    trailing_empty_groups: int
    tail_split_permitted: bool
    zero_groups_skip_owner_rotation: bool
    reason: str
    schedule_last_group_splits: bool | None = None


def _last_group_splits(
    rows: tuple[int, ...], n: int, k: int, tiling: QuantGroupedTiling,
) -> bool:
    """Keep the source owner rotation and test the literal last group."""
    _require_tiling_int(n, "n_must_be_positive_int", minimum=1)
    _require_tiling_int(k, "k_must_be_positive_int", minimum=1)
    _require_tiling_multiple(n, _GROUPED_N_BLOCK, "n_must_be_multiple_of_32")
    _require_tiling_multiple(k, _GROUPED_K_BLOCK, "k_must_be_multiple_of_16")
    if not rows[-1]:
        return False
    n_tiles = _ceildiv(n, tiling.base_n)
    used = tiling.used_cores
    start = sum(_ceildiv(m, tiling.base_m) * n_tiles for m in rows[:-1]) % used
    m_tiles = _ceildiv(rows[-1], tiling.base_m)
    total = m_tiles * n_tiles
    end = (start + total - 1) % used
    if end + 1 > used // 2:
        return False
    remaining = used // (end + 1)
    m_tail = rows[-1] - (m_tiles - 1) * tiling.base_m
    n_tail = n - (n_tiles - 1) * tiling.base_n
    m_split = min(_ceildiv(m_tail, _GROUPED_M_BLOCK), remaining)
    n_split = min(_ceildiv(n_tail, _GROUPED_TAIL_N_GRANULE), remaining)
    while m_split * n_split > remaining:
        if m_split >= n_split:
            m_split -= 1
        else:
            n_split -= 1
    if m_split * n_split <= 1:
        return False
    if total < end + 1:
        raise ValueError(f"unsupported_last_group_split_with_rotated_start:group={len(rows) - 1!r},start={start!r}")
    return True


def check_grouped_gemm_tail_split_legality(
    group_rows_histogram: Sequence[int | Integral],
    *,
    n: int | None = None,
    k: int | None = None,
    tiling: QuantGroupedTiling | None = None,
) -> GroupedGemmTailSplitLegality:
    """Gate 2: validate Grouped GEMM trailing empty-expert tail-splitting legality."""
    validated: list[int] = []
    for raw in group_rows_histogram:
        if isinstance(raw, bool) or not isinstance(raw, Integral) or int(raw) < 0:
            raise ModelingError(f"grouped_gemm_histogram_invalid_row_count:{raw!r}")
        validated.append(int(raw))
    preserved = tuple(validated)
    group_count = len(preserved)
    if group_count == 0:
        return GroupedGemmTailSplitLegality((), 0, 0, -1, -1, 0, False, True, "empty_group_histogram", None)

    nonempty_indices = [idx for idx, rows in enumerate(preserved) if rows > 0]
    nonempty_count = len(nonempty_indices)
    last_group_index = group_count - 1
    last_nonempty_index = nonempty_indices[-1] if nonempty_indices else -1
    trailing_empty = (last_group_index - last_nonempty_index) if nonempty_indices else group_count

    if nonempty_count == 0:
        tail_permitted, reason = False, "all_experts_empty"
    elif preserved[-1] == 0:
        tail_permitted, reason = False, "trailing_empty_expert_disables_tail_split"
    else:
        tail_permitted, reason = True, "original_last_group_tail_split_permitted"

    schedule_splits: bool | None = None
    if n is not None and k is not None and tiling is not None:
        try:
            schedule_splits = _last_group_splits(preserved, int(n), int(k), tiling)
        except ValueError as exc:
            reason = str(exc).partition(":")[0]
            tail_permitted, schedule_splits = False, False

    return GroupedGemmTailSplitLegality(
        preserved_histogram=preserved, group_count=group_count, nonempty_group_count=nonempty_count,
        last_group_index=last_group_index, last_nonempty_group_index=last_nonempty_index,
        trailing_empty_groups=trailing_empty, tail_split_permitted=tail_permitted,
        zero_groups_skip_owner_rotation=True, reason=reason, schedule_last_group_splits=schedule_splits,
    )


IMPLEMENTATION_ID = "arch35_gqmm_mix_nz"
SOURCE_REVISION = "a3925fd49cd256ad478d2faf983bf2961b8ae2c8"
SOURCE_ROOT = "repository://refs/ops-transformer"

# sha256 and byte length of the exact pinned files read for this adapter.
ScheduleSummaryField = str | int | tuple[int, ...] | tuple[dict[str, str | int], ...]
_SOURCE_FILES: tuple[dict[str, str | int], ...] = (
    {"path": "gmm/grouped_matmul/op_kernel/grouped_matmul_apt.cpp",
        "sha256": "320af4dac634a8c9398494cd484150801b67d3280861fda0dd945db1edef0175",
        "bytes": 35169},
    {"path": "gmm/grouped_matmul/op_kernel/arch35/quant_adaptive_sliding_window_templates/quant_block_sch.h",
        "sha256": "55196716e988e3d0b502e21795e0e82d6095a63a7d7d4a8a082ac442cc3f695e",
        "bytes": 17987},
    {"path": "gmm/grouped_matmul/op_kernel/arch35/quant_adaptive_sliding_window_templates/gqmm_mix_online_dynamic.h",
        "sha256": "a2bd4d5b5c296b852c18aca0e09f0221567f530d067d14bd1d5d0304072b8465",
        "bytes": 50576},
    {"path": "gmm/grouped_matmul/op_kernel/arch35/quant_adaptive_sliding_window_templates/quant_utils.h",
        "sha256": "3d58d63fb0311012441259890454e0b331ea02a998e9414305bb92a81eeae952",
        "bytes": 7659},
    {"path": "gmm/grouped_matmul/op_host/op_tiling/arch35/grouped_quant_matmul_tiling.cpp",
        "sha256": "68714d9bc213d807cae10e1392693a08958ef39b20ac6a10a748167453680ad6",
        "bytes": 89866},
)

_WINDOW_LEN = 4
_NZ_N0 = 32
_NZ_K0 = 16
_CUBE_BLOCK = 16
_BASE_K_ALIGNMENT = 32
# The pinned no-transpose branch uses the 128-element inner-axis split
# granule, including NZ weights.  NZ storage blocks alone do not set scheduling.
_TAIL_M_MIN = _CUBE_BLOCK
_TAIL_N_MIN = 128

_X_ELEMENT_BYTES = 1   # INT8 activation, ND
_W_ELEMENT_BYTES = 1   # INT8 weight, FRACTAL_NZ
_Y_ELEMENT_BYTES = 2   # BF16 output
_SCALE_BYTES = 4       # FP32 row/per-channel scale


def _require_int(value: int, reason: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{reason}:{value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{reason}:{value!r}")
    return value


def _require_multiple(value: int, multiple: int, reason: str) -> int:
    if value % multiple:
        raise ValueError(f"{reason}:{value!r}")
    return value


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@dataclass(frozen=True, slots=True)
class SourceMatrixTile:
    """One source-ordered rectangle.

    ``m_offset``/``n_offset`` are element offsets within the original group.
    ``m``/``n`` are actual tile extents and ``k`` is the full K.  The five
    ``*_offset`` fields are global BYTE offsets into the whole INT8 X, INT8 NZ
    W, BF16 Y, FP32 row-scale and FP32 column-scale backing tensors.
    """

    group: int
    ordinal: int
    m_offset: int
    n_offset: int
    m: int
    n: int
    k: int
    x_offset: int
    weight_offset: int
    output_offset: int
    row_scale_offset: int
    column_scale_offset: int


@dataclass(frozen=True, slots=True)
class _GroupSchedule:
    group: int
    rows: int
    m_base_tail: int
    n_base_tail: int
    m_cnt: int
    n_cnt: int
    total_cnt: int
    m_core_num: int
    main_row: int
    m_tail_core_num: int
    start: int
    end: int
    rounds: int
    active_count: int
    m_tile: int
    n_tile: int
    split: bool
    split_end: int
    x_base: int
    weight_base: int
    output_base: int
    row_scale_base: int
    column_scale_base: int

    @property
    def effective_end(self) -> int:
        return self.split_end if self.split else self.end


class QuantGroupedSchedule:
    """Retained O(groups) geometry; no whole-model tile collection."""

    def __init__(
        self,
        expert_rows: tuple[int, ...],
        n: int,
        k: int,
        tiling: QuantGroupedTiling,
    ) -> None:
        rows = self._validate_rows(expert_rows)
        if not isinstance(tiling, QuantGroupedTiling):
            raise ValueError(f"tiling_must_be_QuantGroupedTiling:{tiling!r}")
        n = _require_int(n, "n_must_be_positive_int", minimum=1)
        k = _require_int(k, "k_must_be_positive_int", minimum=1)
        _require_multiple(n, _NZ_N0, "n_must_be_multiple_of_32")
        _require_multiple(k, _NZ_K0, "k_must_be_multiple_of_16")

        self.expert_rows = rows
        self.n = n
        self.k = k
        self.tiling = tiling
        self.total_m = sum(rows)
        self._group_count = len(rows)
        self._groups = self._build_groups()
        self.owner_tile_counts = tuple(
            self._owner_tile_count(owner) for owner in range(tiling.used_cores)
        )

    @staticmethod
    def _validate_rows(expert_rows: tuple[int, ...] | list[int]) -> tuple[int, ...]:
        if not isinstance(expert_rows, (list, tuple)):
            raise ValueError(f"expert_rows_must_be_sequence:{expert_rows!r}")
        rows = tuple(
            _require_int(value, "expert_rows_must_be_nonnegative_int", minimum=0)
            for value in expert_rows
        )
        if not rows:
            raise ValueError("expert_rows_must_not_be_empty")
        return rows

    def _build_groups(self) -> tuple[_GroupSchedule, ...]:
        n, k = self.n, self.k
        tiling = self.tiling
        used = tiling.used_cores
        previous_end = used - 1  # QuantASWBlockSch::Init<true>, endBlockIdx_
        x_base = weight_base = output_base = row_scale_base = column_scale_base = 0
        groups: list[_GroupSchedule] = []

        for group, rows in enumerate(self.expert_rows):
            if rows > 0:
                m_cnt = _ceil_div(rows, tiling.base_m)
                n_cnt = _ceil_div(n, tiling.base_n)
                total_cnt = m_cnt * n_cnt
                m_core_num = min(_WINDOW_LEN, m_cnt)
                main_row = m_cnt // m_core_num - 1
                m_tail_core_num = m_cnt - m_core_num * main_row
                start = 0 if previous_end == used - 1 else previous_end + 1
                end = (total_cnt + start - 1) % used
                rounds = _ceil_div(total_cnt, used)
                active_count = used if total_cnt % used == 0 else total_cnt % used
                m_base_tail = rows - (m_cnt - 1) * tiling.base_m
                n_base_tail = n - (n_cnt - 1) * tiling.base_n

                split = False
                m_tile = n_tile = 1
                split_end = end
                # IsLastGroupAndNeedSplit: literal original last group only.
                if group == self._group_count - 1 and end + 1 <= used // 2:
                    tail_cnt = end + 1
                    remain_tile = used // tail_cnt
                    if remain_tile > 1:
                        m_tile = min(
                            _ceil_div(m_base_tail, _TAIL_M_MIN), remain_tile
                        )
                        n_tile = min(
                            _ceil_div(n_base_tail, _TAIL_N_MIN), remain_tile
                        )
                        while m_tile * n_tile > remain_tile:
                            if m_tile >= n_tile:
                                m_tile -= 1
                            else:
                                n_tile -= 1
                        if m_tile * n_tile > 1:
                            if total_cnt < end + 1:
                                # UpdateBasicIndex<true> computes
                                # blockIdx/(mTailTile*nTailTile) and subtracts
                                # startBlockIdx_. When a single partial round
                                # starts at start > 0 without wrapping
                                # (total_cnt <= end), owners in [start, end]
                                # underflow the unsigned tile index.
                                raise ValueError(
                                    "unsupported_last_group_split_with_rotated_start:"
                                    f"group={group!r},start={start!r}"
                                )
                            split = True
                            split_end = m_tile * n_tile * (end + 1) - 1
                groups.append(
                    _GroupSchedule(
                        group=group,
                        rows=rows,
                        m_base_tail=m_base_tail,
                        n_base_tail=n_base_tail,
                        m_cnt=m_cnt,
                        n_cnt=n_cnt,
                        total_cnt=total_cnt,
                        m_core_num=m_core_num,
                        main_row=main_row,
                        m_tail_core_num=m_tail_core_num,
                        start=start,
                        end=end,
                        rounds=rounds,
                        active_count=active_count,
                        m_tile=m_tile,
                        n_tile=n_tile,
                        split=split,
                        split_end=split_end,
                        x_base=x_base,
                        weight_base=weight_base,
                        output_base=output_base,
                        row_scale_base=row_scale_base,
                        column_scale_base=column_scale_base,
                    )
                )
                previous_end = groups[-1].effective_end

            # UpdateGroupOffset advances even for a zero-row group; the next
            # group consumes the prior group's m and the current bank width.
            x_base += rows * k * _X_ELEMENT_BYTES
            weight_base += n * k * _W_ELEMENT_BYTES
            output_base += rows * n * _Y_ELEMENT_BYTES
            row_scale_base += rows * _SCALE_BYTES
            column_scale_base += n * _SCALE_BYTES

        return tuple(groups)

    def _group_rounds(self, group: _GroupSchedule, owner: int) -> int:
        rounds = group.rounds
        if (owner - group.start) % self.tiling.used_cores >= group.active_count:
            rounds -= 1
        if group.split and group.end < owner <= group.split_end:
            rounds += 1
        return rounds

    def _base_block_index(self, group: _GroupSchedule, owner: int, round_idx: int,
                          is_last_group_round: bool) -> tuple[int, int]:
        used = self.tiling.used_cores
        split_product = group.m_tile * group.n_tile
        new_block = owner // split_product if is_last_group_round else owner
        index = new_block + round_idx * used
        if owner < group.start:
            index += used - group.start
        else:
            index -= group.start
        if index < 0 or index >= group.total_cnt:
            raise ValueError(
                "source_schedule_index_out_of_range:"
                f"group={group.group!r},owner={owner!r},round={round_idx!r}"
            )

        row_idx = index // group.n_cnt // group.m_core_num
        if row_idx < group.main_row:
            m_index = row_idx * group.m_core_num + index % group.m_core_num
            n_index = (index // group.m_core_num) % group.n_cnt
        else:
            row_idx = group.main_row
            tail_index = index - group.main_row * group.m_core_num * group.n_cnt
            m_index = (
                group.main_row * group.m_core_num
                + tail_index % group.m_tail_core_num
            )
            n_index = (tail_index // group.m_tail_core_num) % group.n_cnt
        if row_idx & 1:
            n_index = group.n_cnt - 1 - n_index
        return m_index, n_index

    def _rectangle(self, group: _GroupSchedule, owner: int, round_idx: int,
                   rounds: int) -> tuple[int, int, int, int] | None:
        is_last = (
            group.group == self._group_count - 1
            and round_idx == rounds - 1
            and owner <= group.effective_end
        )
        m_index, n_index = self._base_block_index(group, owner, round_idx, is_last)
        single_m = (self.tiling.base_m if m_index != group.m_cnt - 1
                    else group.m_base_tail)
        single_n = (self.tiling.base_n if n_index != group.n_cnt - 1
                    else group.n_base_tail)
        m_offset = m_index * self.tiling.base_m
        n_offset = n_index * self.tiling.base_n
        if is_last and group.split:
            m_split = _ceil_div(single_m, group.m_tile)
            n_split = _align(_ceil_div(single_n, group.n_tile), _TAIL_N_MIN)
            split_product = group.m_tile * group.n_tile
            m_split_idx = (owner % split_product) % group.m_tile
            n_split_idx = (owner % split_product) // group.m_tile
            m_split_offset = m_split_idx * m_split
            n_split_offset = n_split_idx * n_split
            if m_split_offset >= single_m or n_split_offset >= single_n:
                return None
            single_m = min(m_split, single_m - m_split_offset)
            single_n = min(n_split, single_n - n_split_offset)
            m_offset += m_split_offset
            n_offset += n_split_offset
        return m_offset, n_offset, single_m, single_n

    def _owner_tile_count(self, owner: int) -> int:
        count = 0
        for group in self._groups:
            rounds = self._group_rounds(group, owner)
            count += rounds
            # Only the final split can return before producing its rectangle.
            # Count that endpoint without walking the owner's preceding tiles.
            if group.split and rounds and self._rectangle(
                    group, owner, rounds - 1, rounds) is None:
                count -= 1
        return count

    def iter_owner_tiles(self, owner: int) -> Iterator[SourceMatrixTile]:
        """Yield one owner's tiles in source group/round/block order."""
        owner = _require_int(owner, "owner_must_be_nonnegative_int", minimum=0)
        if owner >= self.tiling.used_cores:
            raise ValueError(f"owner_out_of_range:{owner!r}")

        n, k = self.n, self.k
        ordinal = 0
        for group in self._groups:
            rounds = self._group_rounds(group, owner)
            if rounds <= 0:
                continue
            for round_idx in range(rounds):
                rectangle = self._rectangle(group, owner, round_idx, rounds)
                if rectangle is None:
                    break
                m_offset, n_offset, single_m, single_n = rectangle

                yield SourceMatrixTile(
                    group=group.group,
                    ordinal=ordinal,
                    m_offset=m_offset,
                    n_offset=n_offset,
                    m=single_m,
                    n=single_n,
                    k=k,
                    x_offset=group.x_base + m_offset * k * _X_ELEMENT_BYTES,
                    weight_offset=(
                        group.weight_base + n_offset * k * _W_ELEMENT_BYTES
                    ),
                    output_offset=(
                        group.output_base
                        + (m_offset * n + n_offset) * _Y_ELEMENT_BYTES
                    ),
                    row_scale_offset=(
                        group.row_scale_base + m_offset * _SCALE_BYTES
                    ),
                    column_scale_offset=(
                        group.column_scale_base + n_offset * _SCALE_BYTES
                    ),
                )
                ordinal += 1

    def iter_weight_spans(
        self, tile: SourceMatrixTile, k_offset: int = 0, k_size: int | None = None
    ) -> Iterator[tuple[int, int]]:
        """Yield physical whole-NZ-block weight ranges for ``tile``.

        The returned byte ranges are storage identities only, never DMA
        requests, cache lines or traffic.  A K/16-aligned subpanel has one
        interval per 32-wide N block; full-K rectangles coalesce contiguously.
        """
        if not isinstance(tile, SourceMatrixTile):
            raise ValueError(f"tile_must_be_SourceMatrixTile:{tile!r}")
        if tile.k != self.k:
            raise ValueError(f"tile_k_mismatch:{tile.k!r}")
        k_offset = _require_int(k_offset, "k_offset_must_be_nonnegative_int", minimum=0)
        if k_offset % _NZ_K0:
            raise ValueError(f"unsupported_sub_block_k_offset:{k_offset!r}")
        if k_size is None:
            k_size = self.k - k_offset
        k_size = _require_int(k_size, "k_size_must_be_positive_int", minimum=1)
        if k_size % _NZ_K0 or k_offset + k_size > self.k:
            raise ValueError(f"unsupported_sub_block_k_size:{k_size!r}")
        if tile.n_offset % _NZ_N0 or tile.n % _NZ_N0:
            raise ValueError(
                "weight_spans_require_whole_nz_n_blocks:"
                f"n_offset={tile.n_offset!r},n={tile.n!r}"
            )
        expected_offset = tile.group * self.n * self.k + tile.n_offset * self.k
        if tile.weight_offset != expected_offset:
            raise ValueError(
                f"tile_weight_offset_not_from_schedule:{tile.weight_offset!r}"
            )

        if k_offset == 0 and k_size == self.k:
            yield tile.weight_offset, tile.n * tile.k
        else:
            for n_block in range(tile.n // _NZ_N0):
                yield (
                    tile.weight_offset + n_block * self.k * _NZ_N0
                    + k_offset * _NZ_N0,
                    k_size * _NZ_N0,
                )

    def summary(self) -> dict[str, str | tuple[str, ...] | dict[str, ScheduleSummaryField]]:
        """Compact JSON-serializable declaration; never enumerates tiles."""
        nonempty = [group for group in self._groups]
        rows = self.expert_rows
        trailing_zeros = 0
        for value in reversed(rows):
            if value != 0:
                break
            trailing_zeros += 1
        last = nonempty[-1] if nonempty else None
        return {
            "implementation": IMPLEMENTATION_ID,
            "source": {
                "root": SOURCE_ROOT,
                "revision": SOURCE_REVISION,
                "files": tuple(dict(item) for item in _SOURCE_FILES),
                "dispatch": (
                    "V310_GMM_QUANT_MIX, GMM_DEQUANT_VECTOR, no transpose, "
                    "GQmmMixRegbaseKernel; explicit opt-in import"
                ),
                "host_tiling_recreated": False,
            },
            "support_domain": {
                "activation": "int8_nd",
                "weight": "int8_fractal_nz",
                "scales": "fp32_row_and_per_channel",
                "output": "bf16",
                "transpose": False,
                "bias": False,
                "activation_epilogue": False,
                "group_type": "split_m",
                "group_list_type": 1,
                "single_x_weight_output": True,
                "expert_rows": "explicit_nonnegative_integer_counts_all_groups",
                "n_multiple": _NZ_N0,
                "k_multiple": _NZ_K0,
            },
            "tiling": {
                "base_m": self.tiling.base_m,
                "base_n": self.tiling.base_n,
                "base_k": self.tiling.base_k,
                "used_cores": self.tiling.used_cores,
                "base_k_role": "declared_input_only_schedule_order_independent",
            },
            "geometry": {
                "groups": self._group_count,
                "nonempty_groups": len(nonempty),
                "total_m": self.total_m,
                "n": self.n,
                "k": self.k,
                "rows_min": min(rows),
                "rows_max": max(rows),
                "trailing_empty_groups": trailing_zeros,
                "last_group_splits": bool(last.split) if last else False,
            },
            "schedule": {
                "window_rows": _WINDOW_LEN,
                "owner_rotation": "persists_across_nonempty_groups",
                "zero_group_rotates": False,
                "tail_split_group": "original_last_group_only",
                "tail_min_m": _TAIL_M_MIN,
                "tail_min_n": _TAIL_N_MIN,
                "tail_n_alignment": _TAIL_N_MIN,
                "owner_tile_counts": self.owner_tile_counts,
                "nz_storage_shape": "[E,N/32,K/16,16,32]",
                "tile_ordinal": "per_owner_global_monotonic_zero_based",
            },
            "units": {
                "m_offset": "elements_within_group",
                "n_offset": "elements_within_group",
                "m_n_k": "elements",
                "x_weight_offset": "global_bytes",
                "output_offset": "global_bytes",
                "row_column_scale_offset": "global_bytes",
            },
            "omitted": (
                "no latency, resource rate, floor, multiplier or fit",
                "no cache/L2/full-bank residency or active-traffic inference",
                "no scalar group-loop, sync, startup or replay cost",
                "no MatmulImpl internal transaction, fractal padding or DMA claim",
                "no host tiling recreation or inferred base_m/base_n/base_k",
                "no loaded historical binary/tiling identity",
                "no native dispatch or default frontend selection change",
                "weight spans are storage identity only, not DMA requests/traffic",
            ),
        }


def plan_quant_grouped(
    expert_rows: tuple[int, ...],
    n: int,
    k: int,
    tiling: QuantGroupedTiling,
) -> QuantGroupedSchedule:
    """Build the source-ordered schedule for one explicit grouped invocation."""
    return QuantGroupedSchedule(expert_rows, n, k, tiling)


GROUPED_MOE_DESCRIPTOR = LeafKernelDescriptor(
    "grouped_moe", frozenset({"matrix"}),
    frozenset(_SUPPORTED_ABIS),
    GroupedMoeKernel(), declared_feature_flags=frozenset({_FUSION}),
)
