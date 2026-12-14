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
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    GMM_ACTIVATION_SCALE_PORTS,
    GMM_WEIGHT_SCALE_PORTS,
    PhysicalKernelOp,
    estimated_group_rows,
    invocation_tensor_scale_demand,
)
from mindie_agent.sim.ir.physical_plan import zipf_active_experts as zipf_active_experts
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    matrix_fixpipe_terms,
    matrix_handoff_ms,
    matrix_load_cap,
    matrix_paired_aivs,
)
from mindie_agent.sim.prediction.operators.vector.leaf import (
    vector_program_ub_peak,
    vector_term_stages,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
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
_DEQUANT_CAST_OPS_PER_OUTPUT = 2  # INT32->FP32 cast on both gate and up halves.
_GROUP_OFFSET_OPS = 3  # A, B and C offsets per live group.
_INT4_UNPACK_OPS_PER_BYTE = 3
_LEGACY_TILE_M = 128
_HALF_TILE_M = 256
_ANTIQ_TILE_M_WITH_BIAS = 240
_A5_HALF_L0_TILE_K = 64
# GMMTiling::FindBestSingleNPertoken and NZ MX use fixed per-owner panel sizes.
_DECODE_MAX_GROUP_ROWS = 32
_DECODE_SINGLE_N = 1024
_MX_NZ_L1_SLOTS = 3
_MX_K_PANEL_BYTES = 128
_CUBE_FRACTAL_BITS = 256
# CountMaxDim reserves one channel scale vector for each branch plus output.
_DEQUANT_HOST_RESERVED_BYTES = 1024
_DEQUANT_UB_LINE_BYTES = 32
_DEQUANT_SCALE_COLUMNS = 3
_DEQUANT_GUARD_ELEMENTS = _DEQUANT_UB_LINE_BYTES // _ACCUMULATOR_BYTES
_DEQUANT_PACK_WIDTHS = (2048, 4096)
_DEQUANT_PACK_ELEMENTS = 4096 * 4
_DEQUANT_CAST_SCALE_NARROW_OPS = 4
_MSD_CORRECTION_OPS = 3
_SWIGLU_ROW_QUANT_OPS = 4
_ANTIQ_M_RESPLIT = 4
_L1_PANEL_K = 256
_PING_PONG_SLOTS = 2
_FOLDED_PANEL_MIN_BATCHES = 3  # Prologue (1) + steady (N-2) + tail (1) folds only batches > 3.
_CUBE_TILE_N = 256
_CUBE_FRACTAL_MN = 16
_TILE_OFFSET_OPS = 3  # Output tile A, B and C coordinates.
_ANTIQ_REGISTER_BYTES = 256
_DEFAULT_ANTIQ_GROUP_K = 32
_FP32_BYTES = 4
_EPILOGUE_VECTOR_LANES = 16
_EPILOGUE_FRAGMENT_BYTES_PER_LANE = 12  # FP32 gate, value and output.
_MAX_PANEL_PIPELINE_BATCHES = 32  # Bound replay stages independently of bank size.
_A8W4_K_UNIT = 64  # Arch22 INT4 packed K-alignment (32 bytes = 64 nibbles).
_A8W4_MSD_MAX_K = 18432  # Arch22 MSD UB pre-process row ceiling.
_A8W4_MSD_N_OVER_M_RATIO = 4  # Arch22 MSD aspect-ratio trigger N / avg_m > 4.
_FP8_BLOCK_QUANT_K = 128  # Arch35 128x128 block-quant K group extent.
_FP8_BLOCK_ACCUM_OPS = 2  # Scale multiply + running FP32 accumulate per K group.
_OPS_PER_TFLOP = 1e12
_FP8_DTYPES = frozenset({DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2})
_BIAS_PORT_NAMES = frozenset({"bias", "biases"})
_OFFSET_PORT_NAMES = frozenset({"antiquant_offset", "weight_zero_point", "offset"})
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
    # Count/cumsum describe the on-device encoding. A runtime group_list
    # port does not supply a host-side histogram during blind compilation.
    if not rows and not group.group_list and group.group_list_type != "key_value":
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
        return estimated_group_rows(spec.m, cohort_tokens, banks, declared_banks, group.declared_active_banks)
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
    base_m: int
    base_n: int
    mte1_a_bytes: int
    mte1_scale_bytes: int
    bypass_weight: bool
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


_Owners = tuple[tuple[tuple[int, int, int], ...], ...]


def _tail_owners(owners: _Owners, rows: tuple[int, ...], tile: Bf16Tile, n: int) -> _Owners:
    """Split the final ASWT round on legal M16/N128 boundaries only."""
    used = len(owners)
    tail = sum(map(len, owners)) % used
    if not tail or tail > used // 2 or any(bucket[-1][0] != len(rows) - 1 for bucket in owners[:tail]):
        # A rotated partial round would index tiles of the preceding group.
        return owners
    spare = used // tail
    m_parts = min(_ceildiv((rows[-1] - 1) % tile.m + 1, _CUBE_FRACTAL_MN), spare)
    n_parts = min(_ceildiv((n - 1) % tile.n + 1, _GROUPED_TAIL_N_GRANULE), spare)
    while m_parts * n_parts > spare:
        if m_parts >= n_parts:
            m_parts -= 1
        else:
            n_parts -= 1
    if m_parts * n_parts == 1:
        return owners
    buckets = [list(pieces[:-1] if owner < tail else pieces) for owner, pieces in enumerate(owners)]
    for parent, pieces in enumerate(owners[:tail]):
        expert, height, width = pieces[-1]
        bm = _align(_ceildiv(height, m_parts), _CUBE_FRACTAL_MN)
        bn = _align(_ceildiv(width, n_parts), _GROUPED_TAIL_N_GRANULE)
        for m_part, m_start in enumerate(range(0, height, bm)):
            for n_part, n_start in enumerate(range(0, width, bn)):
                owner = (parent * m_parts + m_part) * n_parts + n_part
                buckets[owner].append((expert, min(bm, height - m_start), min(bn, width - n_start)))
    return tuple(tuple(bucket) for bucket in buckets)


def _matrix_work(spec: MatrixKernelSpec, group: GroupedMatrixParams, rows: tuple[int, ...],
                 arch: DieMicroarchSpec, compute: str,
                 epilogue: MxQuantEpilogueParams, available_cores: int, *, has_l2: bool,
                 half_ping_pong: bool, catlass: bool, warm_weights: bool, antiquant: _Antiquant,
                 scale_bank_bytes: Slot[int] = EMPTY_SLOT, paired_gate: bool = False,
                 tensor_api: bool = False, fp8_block_k: int = 0, a5_mix: bool = False) -> _MatrixWork:
    """[Cohesive-Pipeline] Price panel traffic and issue on each Cube owner."""
    a = _dtype(spec.dtype_a)
    b = _weight_dtype(spec.dtype_b)
    a_bits, b_bits = _bits(a), _bits(b)
    fractal_k = _CUBE_FRACTAL_BITS // _bits(compute)
    unpack_weight = b == "int4" and a in {"bf16", "fp16"}
    native_antiquant = unpack_weight and arch.has_ub_to_l1
    a_mx = a in _MX_BITS or epilogue.act_mx_scaled
    b_mx = b in _MX_BITS or epilogue.weight_mx_scaled
    mx = arch.has_ub_to_l1 and a_mx and b_mx
    mx_cast = mx and a_bits == 8 and b_bits == 4
    # GMMTiling::FindBestSingleNPertoken assigns one owner several baseN
    # tiles. The physical L0B panel and the INT32 workspace still use baseN.
    decode_strip = (not arch.has_ub_to_l1 and a == b == "int8" and spec.layout_b in _NZ_LAYOUTS
                    and spec.variant == "grouped_gemm" and spec.output_dtype != "int32"
                    and sum(rows) <= _DECODE_MAX_GROUP_ROWS * len(rows) and spec.n >= 2 * _DECODE_SINGLE_N
                    and _ceildiv(spec.n, _CUBE_TILE_N) * len(rows) > available_cores
                    and not (spec.tile_n or group.base_n))
    double_l0 = mx or paired_gate or (arch.has_l0c_to_ub and fp8_block_k > 0)

    # The ND basic-block controller uses smaller N tiles for narrow problems.
    # NZ uses the separate resplit family, and explicit tiling takes precedence.
    antiquant_basic = native_antiquant and spec.layout_b == "ND"
    default_m = _HALF_TILE_M if half_ping_pong or native_antiquant or double_l0 else _LEGACY_TILE_M
    if antiquant_basic and spec.has_bias:
        default_m = _ANTIQ_TILE_M_WITH_BIAS
    default_n = _CUBE_TILE_N // 2 if tensor_api else _CUBE_TILE_N
    if antiquant_basic and spec.n < default_n * available_cores:
        default_n //= _PING_PONG_SLOTS
    base_m = _align(spec.tile_m or group.base_m or default_m, _CUBE_FRACTAL_MN)
    base_n = _align(spec.tile_n or group.base_n or default_n, _CUBE_FRACTAL_MN)
    slices = 2 if paired_gate else 1
    n_extent = spec.n // slices
    tile_m = min(base_m, _align(max(rows), _CUBE_FRACTAL_MN))
    tile_n = min(base_n, _align(n_extent, _CUBE_FRACTAL_MN))
    l0c_slots = _PING_PONG_SLOTS if double_l0 else 1
    # Preserve N ownership on paired gate/up. Bound M first if DB L0C
    # cannot hold two full squares. Tail rows remain independently padded.
    tile_m = min(tile_m, arch.l0c_bytes // (tile_n * _ACCUMULATOR_BYTES * 16 * l0c_slots) * 16)
    if tile_m < _CUBE_FRACTAL_MN:
        raise ValueError("grouped_matrix_tile_exceeds_l0c_capacity")
    single_n = _DECODE_SINGLE_N if decode_strip else tile_n
    a_cube_bits = a_bits
    b_cube_bits = _bits(compute) if unpack_weight or mx_cast or epilogue.dequant_before_compute else b_bits
    l0_slots = _PING_PONG_SLOTS if half_ping_pong or native_antiquant or double_l0 or a5_mix else 1
    l1_slots = _MX_NZ_L1_SLOTS if mx and spec.layout_b in _NZ_LAYOUTS else l0_slots
    k_limit = min(arch.l0a_bytes * 8 // (l0_slots * tile_m * a_cube_bits),
                  arch.l0b_bytes * 8 // (l0_slots * tile_n * b_cube_bits))
    requested_k = spec.tile_k or (_A5_HALF_L0_TILE_K if (catlass and half_ping_pong) or native_antiquant else
                                  fp8_block_k or epilogue.l1_k_tile or _L1_PANEL_K)
    if mx and not spec.tile_k:
        requested_k = _MX_K_PANEL_BYTES * 8 // max(a_bits, b_cube_bits)
    tile_k = min(_align(requested_k, fractal_k),
                 k_limit // fractal_k * fractal_k, _align(spec.k, fractal_k))
    if tile_k == 0:
        raise ValueError("grouped_matrix_tile_exceeds_l0_capacity")
    l0a = tile_m * _row_bytes(tile_k, a_cube_bits)
    l0b = tile_n * _row_bytes(tile_k, b_cube_bits)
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
    n_tiles = _ceildiv(n_extent, single_n)
    issued_n = slices * _align(n_extent, 16)
    issued_k = _align(spec.k, fractal_k)
    if spec.split_k > 1:
        raise ValueError("grouped_matrix_split_k_requires_partial_output_contract")
    # Assign GMM tiles over the complete histogram. A single scheduler slot
    # owns both halves in CGMCT and consecutive baseN tiles in A3 decode.
    tile = Bf16Tile(tile_m, single_n, tile_k, 0)
    if catlass:
        owners = catlass_owner_tiles(rows, n_extent, tile, available_cores)
    elif len(set(per_expert_m)) == 1 and per_expert_m[0] == tile_m:
        owners = owner_tiles(rows, n_extent, tile, available_cores)
        if mx and not paired_gate and rows[-1]:
            owners = _tail_owners(owners, rows, tile, n_extent)
    else:
        buckets: list[list[tuple[int, int, int]]] = [[] for _ in range(available_cores)]
        cursor = 0
        for bank, (r, base) in enumerate(zip(active, per_expert_m, strict=True)):
            for m_start in range(0, r, base):
                for n_start in range(0, n_extent, single_n):
                    buckets[cursor % available_cores].append((bank, min(r - m_start, base), min(n_extent - n_start, single_n)))
                    cursor += 1
        owners = tuple(tuple(bucket) for bucket in buckets)
    owner_flops = []
    owner_load_bytes = 0
    owner_output_tiles = 0
    extra_a = extra_b = extra_a_scale = extra_b_scale = 0
    extra_m = extra_n = 0
    for pieces in owners:
        owner_flops.append(sum(2 * _align(m, 16) * _align(n, 16) * issued_k * slices for _, m, n in pieces))
        owner_output_tiles = max(owner_output_tiles, sum(slices * _ceildiv(n, tile_n) for _, _, n in pieces))
        owner_load_bytes = max(owner_load_bytes, sum(
            _operand_bytes(m, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS, transpose=not spec.transpose_a)
            + m * a_scale + slices * (_operand_bytes(n, spec.k, b, nz=spec.layout_b in _NZ_LAYOUTS,
                                                    transpose=spec.transpose_b)
                                     + _ceildiv(n * scale_bank, spec.n)
                                     + n * (b_offset + _FP32_BYTES * spec.has_bias))
            for _, m, n in pieces
        ))
    # Only split tail tiles re-read one operand. The other tiles reuse A
    # across the gate/up pair, or across all baseN panels in one singleN.
    if mx and not paired_gate:
        extra_m = sum(m for pieces in owners for _, m, _ in pieces) - sum(active) * n_tiles
        extra_n = sum(n for pieces in owners for _, _, n in pieces) - spec.n * sum(m_tiles)
        extra_a_scale, extra_b_scale = extra_m * a_scale, extra_n * b_scale
        extra_a = extra_m * _row_bytes(spec.k, a_bits) + extra_a_scale
        extra_b = extra_n * _row_bytes(spec.k, b_bits) + extra_b_scale

    # Concurrent expert working sets share a single L2. A one-strip bank
    # has no future M wave and bypasses L2 to preserve activation reuse.
    bypass = spec.l2_weight_cache_disable or max(m_tiles) <= 1
    a_hits = b_hits = a_scale_hits = 0
    if has_l2:
        capacity = int(arch.l2_bytes * arch.l2_effective_fraction)
        concurrent = min(len(active), _ceildiv(available_cores, n_tiles))
        resident_weight = 0 if bypass else concurrent * weight
        for r, base, a_bytes, count in zip(active, per_expert_m, activation, m_tiles, strict=True):
            strip = min(base, r)
            strip_bytes = (_operand_bytes(strip, spec.k, a, nz=spec.layout_a in _NZ_LAYOUTS,
                                          transpose=not spec.transpose_a) + strip * a_scale)
            if concurrent * strip_bytes + resident_weight <= capacity:
                a_hits += a_bytes * (n_tiles - 1)
                a_scale_hits += r * a_scale * (n_tiles - 1)
                if not bypass:
                    b_hits += weight * (count - 1)
        if sum(activation) + resident_weight <= capacity:
            a_hits += extra_a
            a_scale_hits += extra_a_scale
            if not bypass:
                b_hits += extra_b
        if warm_weights and not bypass:
            output_bytes = sum(active) * _row_bytes(spec.n, _bits(spec.output_dtype))
            footprint = len(active) * weight + sum(activation) + output_bytes
            if footprint <= capacity:
                b_hits = weight * sum(m_tiles) + extra_b
    weight_reloads = sum(m_tiles)
    a_scale_cube = _scale_row(issued_k, 0, "", mx=a_mx)
    b_scale_cube = _scale_row(issued_k, 0, "", mx=b_mx)
    dequant_ops = dequant_bytes = dequant_ub_bytes = 0
    register_work: tuple[PipeWorkTerm, ...] = ()
    panel_k = tile_k
    if l0_slots > 1:
        l1_k_limit = arch.l1_bytes * 8 // (l1_slots * (tile_m * a_cube_bits + tile_n * b_cube_bits))
        panel_target_k = fp8_block_k if fp8_block_k else (epilogue.l1_k_tile or _L1_PANEL_K)
        panel_k = min(_align(panel_target_k, fractal_k),
                      l1_k_limit // fractal_k * fractal_k, issued_k)
    # The payload-only K limit is an upper bound. Reserve the expanded,
    # paired MX scale rows for each resident panel as well.
    while panel_k:
        scale_tile_bytes = (tile_m * _scale_row(panel_k, 0, "", mx=a_mx)
                            + tile_n * _scale_row(panel_k, 0, "", mx=b_mx))
        l1 = l1_slots * (tile_m * _row_bytes(panel_k, a_cube_bits)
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
    if mx_cast:
        dequant_ops = dequant_bytes = (spec.n * weight_reloads + extra_n) * spec.k
        # Two vector owners share the packed and expanded stripe.
        dequant_ub_bytes = _PING_PONG_SLOTS * _ceildiv(tile_n, 2) * (_row_bytes(tile_k, 4) + tile_k)
        if dequant_ub_bytes > arch.ub_bytes - arch.simt_ub_carveout_bytes:
            raise ValueError("grouped_matrix_mx_cast_exceeds_ub")
    m_l0 = sum(_align(m, 16) * slices * _ceildiv(n, tile_n) for pieces in owners for _, m, n in pieces)
    n_l0 = sum(_align(n, 16) * slices for pieces in owners for _, _, n in pieces)
    a_l0 = m_l0 * _row_bytes(issued_k, a_cube_bits)
    b_l0 = n_l0 * _row_bytes(issued_k, b_cube_bits)
    scale_l0 = m_l0 * a_scale_cube + n_l0 * b_scale_cube
    panels, tail = divmod(spec.k, panel_k)
    panel_waves = owner_output_tiles * (panels + bool(tail))
    return _MatrixWork(
        sum(owner_flops), 2 * sum(active) * spec.n * spec.k, max(owner_flops),
        sum(activation) * n_tiles + extra_a, weight * weight_reloads + extra_b,
        weight_params * weight_reloads + extra_b_scale, weight, a_hits, b_hits,
        a_l0 + b_l0, l1, l0_slots * l0a, l0_slots * l0b,
        l0c_slots * tile_m * tile_n * _ACCUMULATOR_BYTES, panel_waves, sum(bool(p) for p in owners), owner_load_bytes,
        owner_output_tiles, panels * _ceildiv(panel_k, tile_k) + _ceildiv(tail, tile_k), panel_k, tile_n,
        base_m, base_n, a_l0, scale_l0, bypass,
        dequant_ops, dequant_bytes, dequant_ub_bytes, register_work,
        sum(active) * a_scale * n_tiles + extra_a_scale, a_scale_hits, scale_bank * weight_reloads + extra_b_scale,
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


def _epilogue_ops(
    live: int, width: int, *, mx_output: bool, scaled_inputs: bool, smooth_scale: bool,
    dequant_cast: bool = False,
) -> int:
    items = live * width
    # SiLU: negate, exp, add, divide, then multiply by the other half.
    # Quantization: abs, reduction, scale, normalize and convert the dtype.
    scale_groups = live * (2 * _ceildiv(width, 64) if mx_output else 1)
    reductions = items - (live * _ceildiv(width, _MX_SCALE_BLOCK) if mx_output else live)
    aiv_ops = 5 * items + 3 * items + reductions + scale_groups + 4 * items * scaled_inputs
    aiv_ops += _DEQUANT_CAST_OPS_PER_OUTPUT * items * dequant_cast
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
                                      aiv_ops=share(work.aiv_ops),
                                      aiv_ops_by_dtype=tuple((dtype, share(ops)) for dtype, ops in work.aiv_ops_by_dtype),
                                      mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                                      fixpipe_bytes=share(work.fixpipe_bytes),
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


def _folded_panel_pipeline(
    pipes: tuple[LeafStageSpec, ...], batches: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Fold ``batches > 3`` panel pipelines into prologue (1) + parallel steady (N-2) + tail (1).

    Conserves every resource/HBM term bit-exactly while keeping exact tandem-pipeline makespan
    and bounding total per-core stages to ``3 * len(pipes)``.
    """
    if batches <= _FOLDED_PANEL_MIN_BATCHES:
        return _panel_pipeline(pipes, batches)
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    phase_ids: list[tuple[str, ...]] = []
    bounds = ((0, 1), (1, batches - 1), (batches - 1, batches))
    for phase_idx, (lo, hi) in enumerate(bounds):
        weight = hi - lo

        def share(amount: float, lo: int = lo, hi: int = hi, weight: int = weight) -> float:
            if isinstance(amount, int):
                return amount * hi // batches - amount * lo // batches
            return amount * weight / batches

        def access_share(access: DirectionalHbmAccess, lo: int = lo, hi: int = hi) -> DirectionalHbmAccess:
            hit = access.hit_bytes * hi // batches - access.hit_bytes * lo // batches
            miss = access.miss_bytes * hi // batches - access.miss_bytes * lo // batches
            return replace(
                access, logical_bytes=hit + miss, aligned_bytes=hit + miss,
                hit_bytes=hit, miss_bytes=miss, dram_service_bytes=miss,
            )

        if phase_idx == 0:
            ids = tuple(pipe.stage_id for pipe in pipes[:-1]) + (f"{pipes[-1].stage_id}_0",)
        elif phase_idx == 1:
            ids = tuple(f"{pipe.stage_id}_steady" for pipe in pipes)
        else:
            ids = tuple(f"{pipe.stage_id}_tail" for pipe in pipes[:-1]) + (pipes[-1].stage_id,)
        for name, pipe in zip(ids, pipes, strict=True):
            work = pipe.work
            stages.append(replace(
                pipe, stage_id=name, latency_ms=pipe.latency_ms * weight / batches,
                work=ResourceWorkTerms(
                    aic_flops=tuple((dtype, share(ops)) for dtype, ops in work.aic_flops),
                    aiv_ops=share(work.aiv_ops),
                    aiv_ops_by_dtype=tuple((dtype, share(ops)) for dtype, ops in work.aiv_ops_by_dtype),
                    mte1_bytes=share(work.mte1_bytes), mte3_bytes=share(work.mte3_bytes),
                    fixpipe_bytes=share(work.fixpipe_bytes),
                    extended=tuple(replace(term, amount=share(term.amount)) for term in work.extended),
                ),
                hbm_accesses=tuple(map(access_share, pipe.hbm_accesses)),
            ))
        if phase_idx != 1:
            edges.extend(SyncEdge(src, dst) for src, dst in pairwise(ids))
        if phase_ids:
            edges.extend(SyncEdge(src, dst) for src, dst in zip(phase_ids[-1], ids, strict=True))
        phase_ids.append(ids)
    return tuple(stages), tuple(edges)


_SWIGLU_WS_BYTES = 64 * 1024 * 1024
_DEQUANT_AIV_LIMIT = 36
_DEQUANT_FULL_WIDTH = 5120
_DEQUANT_BARRIERS = 16


def _sync_all(hw: ResolvedHardwareEnv, name: str, *, count: int = 1) -> LeafStageSpec:
    barrier = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
    if not barrier.found and hw.primitive_binding.mode != "disabled":
        raise ModelingError("sync_latency_unpriced:P13_crosscore_sync:mode0_aiv_barrier_ns")
    return LeafStageSpec(name, latency_ms=count * barrier.value_or(0.0) / 1e6, keep_empty=True, stage_role=StageRole.SYNC)


def _dequant_owners(
    spec: MatrixKernelSpec, arch: DieMicroarchSpec, live: int, groups: int, available: int,
) -> tuple[int, int]:
    """DequantSwigluQuantDskTiling::CountMaxDim packs UB rows before assigning cores."""
    width = spec.n // 2
    if arch.has_l0c_to_ub:
        return min(live, available), min(width, _DEQUANT_FULL_WIDTH) * _EPILOGUE_FRAGMENT_BYTES_PER_LANE
    indexed = spec.grouped.value.group_list_type == "key_value"
    cut = (groups > 0 and live // groups <= 16 and (
        groups >= 64 if indexed else groups >= 32 and spec.dtype_a == DTypeCode.INT32 and not spec.has_bias
    ))
    # Fixed channel scales, optional bias, and double-buffered token rows.
    fixed = (_DEQUANT_HOST_RESERVED_BYTES + _DEQUANT_UB_LINE_BYTES
             + (_DEQUANT_SCALE_COLUMNS + 2 * spec.has_bias) * width * _FP32_BYTES)
    row = 2 * (spec.n + _DEQUANT_GUARD_ELEMENTS) * _FP32_BYTES + width + _FP32_BYTES + spec.n * _FP32_BYTES
    packed = (_DEQUANT_PACK_ELEMENTS // spec.n if spec.n in _DEQUANT_PACK_WIDTHS and not spec.has_bias
              else (arch.ub_bytes - fixed) // row)
    if packed <= 0:
        raise ModelingError("grouped_dequant_row_exceeds_ub")
    # Host CountMaxDim reserves a second activation slot for general shapes.
    # The device's xActQueue_ uses DB_BUFFER=1, including the 2048/4096 cases.
    peak = fixed - _DEQUANT_HOST_RESERVED_BYTES + (row - (spec.n + _DEQUANT_GUARD_ELEMENTS) * _FP32_BYTES) * packed
    if cut:
        return min(live, available), peak
    used = min(_DEQUANT_AIV_LIMIT, available, _ceildiv(live, packed))
    return used, peak


@dataclass(frozen=True, slots=True)
class _GmmPath:
    msd: bool
    unpack_bank: bool
    mx_cast: bool
    paired_gate: bool
    tensor_api: bool
    mixed_output: bool
    aligned_cast: bool
    strips: int
    workspace: int
    k_groups: int = 1
    fp8_block_k: int = 0
    has_nonempty_bias: bool = False


def _gmm_path(op: PhysicalKernelOp, arch: DieMicroarchSpec, spec: MatrixKernelSpec, *,
              fused: bool, live: int, group_count: int, mx: bool, epilogue: MxQuantEpilogueParams) -> _GmmPath:
    names = tuple(name.lower() for name in op.abi_binding.device_kernel_expansion)
    w4a8 = spec.dtype_a == DTypeCode.INT8 and spec.dtype_b == DTypeCode.INT4
    bias_port = next((p for p in op.input_ports if p.port_name in _BIAS_PORT_NAMES), None)
    has_nonempty_bias = spec.has_bias or (bias_port is not None and bias_port.payload_bytes > 0)
    with_offset = any(
        p.port_name in _OFFSET_PORT_NAMES and p.payload_bytes > 0 for p in op.input_ports
    )
    # Arch22 GroupedMatmul selects MSD when bias is non-empty and
    # (tuningConfig == 0 || avg_m == 0 || N / avg_m > 4 || withOffset).
    tuning_config = 0
    avg_m = tuning_config if tuning_config != 0 else (live // group_count if group_count > 0 else 0)
    msd_tiling = (
        group_count > 0
        and spec.k > 0
        and spec.k % _A8W4_K_UNIT == 0
        and spec.k <= _A8W4_MSD_MAX_K
        and has_nonempty_bias
        and (
            tuning_config == 0
            or avg_m == 0
            or spec.n // avg_m > _A8W4_MSD_N_OVER_M_RATIO
            or with_offset
        )
    )
    msd = w4a8 and not arch.has_ub_to_l1 and (fused or any("msd" in name for name in names) or msd_tiling)
    mx_cast = mx and _bits(spec.dtype_a) == 8 and _bits(spec.dtype_b) == 4
    paired_gate = fused and arch.has_l0c_to_ub
    tensor_api = paired_gate and any("tensorapi" in name or "tensor_api" in name for name in names)
    has_act_scale = (
        bool(spec.activation_scale_format)
        or any(p.port_name in GMM_ACTIVATION_SCALE_PORTS for p in op.input_ports)
    )
    fp8_pair = spec.dtype_a in _FP8_DTYPES and spec.dtype_b in _FP8_DTYPES
    fp8_block_quant = (
        not fused
        and not mx
        and arch.has_l0c_to_ub
        and fp8_pair
        and spec.output_dtype in (DTypeCode.FP16, DTypeCode.BF16)
        and (
            spec.activation_scale_format == DTypeCode.FP32
            or spec.weight_scale_format == DTypeCode.FP32
            or has_act_scale
        )
    )
    k_groups = 1
    fp8_block_k = 0
    if fp8_block_quant and spec.k > 0:
        act_group = epilogue.activation_scale_group_size or next(
            (p.scale_group_size for p in op.input_ports if p.dtype in _FP8_DTYPES and p.scale_group_size > 0),
            0,
        )
        wt_group = epilogue.weight_scale_group_size or next(
            (p.scale_group_size for p in op.input_ports if p.port_name in {"weight", "weights"} and p.scale_group_size > 0),
            0,
        )
        block_k = act_group or wt_group or _FP8_BLOCK_QUANT_K
        if block_k < spec.k:
            k_groups = _ceildiv(spec.k, block_k)
            fp8_block_k = block_k
    mixed = (
        not fused
        and spec.output_dtype in (DTypeCode.FP16, DTypeCode.BF16)
        and (
            (spec.dtype_a == DTypeCode.INT8 and (w4a8 or has_act_scale))
            or fp8_block_quant
        )
    )
    strips = 1
    workspace = 0
    if fused and not paired_gate:
        # Both A3 host tilers reserve two alternating user workspaces.
        row = spec.n * _ACCUMULATOR_BYTES + (spec.k if msd else 0)
        limit = _SWIGLU_WS_BYTES // (_PING_PONG_SLOTS * row)
        if not limit:
            raise ModelingError("grouped_swiglu_row_exceeds_workspace")
        workspace = min(live, _PING_PONG_SLOTS * limit) * row
        v2 = op.abi_binding.aclnn_symbol.endswith("V2")
        if msd or live > _PING_PONG_SLOTS * limit:
            strips = _ceildiv(live, limit)
        elif v2:
            strips = _ceildiv(live, spec.tile_m or spec.grouped.value.base_m or _LEGACY_TILE_M)
    return _GmmPath(
        msd, w4a8 and not msd, mx_cast, paired_gate, tensor_api, mixed,
        mx_cast and any("aligned" in name and "unaligned" not in name for name in names),
        strips, workspace, k_groups, fp8_block_k, has_nonempty_bias,
    )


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
    if op.implicit_weight_scale_bytes and spec.weight_scale_format == DTypeCode.FP8_E8M0:
        epilogue = replace(epilogue, weight_mx_scaled=True, weight_mx_padded=True)
    if gated and (spec.n % 2 or epilogue.epilogue_activation not in {"none", "swiglu", "situ"}):
        raise ValueError("grouped_moe_swiglu_requires_paired_columns")
    algebra = op.semantics.value if op.semantics.present else None
    situ_program = algebra if isinstance(algebra, VectorSemantics) and algebra.situ.present else None
    if situ and (hw.soc_arch != "A5" or situ_program is None or epilogue.epilogue_activation != "situ"
                 or not (epilogue.act_mx_scaled and epilogue.weight_mx_scaled)):
        raise ModelingError("grouped_situ_requires_bound_mx_vector_terms")
    mx_matrix = hw.soc_arch == "A5" and (
        epilogue.act_mx_scaled or spec.dtype_a in _MX_BITS or spec.activation_scale_format == DTypeCode.FP8_E8M0
    ) and (
        epilogue.weight_mx_scaled or spec.dtype_b in _MX_BITS or spec.weight_scale_format == DTypeCode.FP8_E8M0
    )
    if mx_matrix:
        epilogue = replace(epilogue, act_mx_scaled=True, weight_mx_scaled=True)
    rows, minimum_active = _groups(op, spec, group)
    live = sum(rows)
    path = _gmm_path(op, arch, spec, fused=fused, live=live, group_count=len(rows), mx=mx_matrix, epilogue=epilogue)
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
    dequant_workspace = path.workspace
    output_owners: tuple[int, ...] = ()
    schedule_start = 0
    register_work: tuple[PipeWorkTerm, ...] = ()
    cube_us = epilogue_us = 0.0
    accumulator = live * spec.n * (_bits(spec.dtype_a) // 8 if dequant else _ACCUMULATOR_BYTES)
    inputs = op.input_ports
    activation_port = _operand_port(inputs, "activation", "x", "input", "x1", "payload", "expanded_x", "output")
    weight_port = _operand_port(inputs, "weight", "weights", "x2", "w")
    activation_scale = _operand_port(inputs, *GMM_ACTIVATION_SCALE_PORTS)
    weight_scale = _operand_port(inputs, *GMM_WEIGHT_SCALE_PORTS)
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
    if activation_port.present:
        payload = next(p for p in inputs if p.port_name == activation_port.value.value)
        if not activation_scale.present and payload.scale_bytes:
            activation_scale = Slot.of(PortName("scale_a"))
        # Block-scaled FP8 carries one FP32 per K group, unlike per-token INT8.
        if (not epilogue.act_mx_scaled and payload.scale_group_size
                and payload.scale_dtype == spec.activation_scale_format):
            epilogue = replace(epilogue, activation_scale_group_size=payload.scale_group_size)
    if path.fp8_block_k and not epilogue.activation_scale_group_size:
        epilogue = replace(epilogue, activation_scale_group_size=path.fp8_block_k)
    if path.fp8_block_k and not scale_bank_bytes.present and not epilogue.weight_scale_group_size:
        epilogue = replace(epilogue, weight_scale_group_size=path.fp8_block_k)
    if path.mx_cast and not weight_scale.present:
        # Even an implicit E8M0 plane is a Cube input. Only the nibble
        # payload passes through AIV before the UB→L1 handoff.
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
        matrix_spec = replace(spec, has_bias=path.has_nonempty_bias) if path.has_nonempty_bias and not spec.has_bias else spec
        matrix_rows = rows
        if path.msd:
            matrix_rows = tuple(2 * count for count in rows)
            matrix_spec = replace(matrix_spec, dtype_a=DTypeCode.INT4, compute_dtype=DTypeCode.INT4, activation_scale_format="")
        elif path.unpack_bank:
            matrix_spec = replace(matrix_spec, dtype_b=DTypeCode.INT8, compute_dtype=DTypeCode.INT8)
        elif path.mx_cast:
            matrix_spec = replace(matrix_spec, compute_dtype=DTypeCode.MXFP8)
        precision = operator_choice(_dtype(matrix_spec.compute_dtype), _PRECISIONS)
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
        matrix = _matrix_work(matrix_spec, group, matrix_rows, arch, precision, epilogue,
                              len(aics), has_l2=hw.l2_service_bytes_per_s > 0,
                              half_ping_pong=half_ping_pong, catlass=abi.implementation_id == "catlass_grouped_gemm_bf16",
                              warm_weights=warm_weights, antiquant=antiquant, scale_bank_bytes=scale_bank_bytes,
                              paired_gate=path.paired_gate, tensor_api=path.tensor_api,
                              fp8_block_k=path.fp8_block_k, a5_mix=arch.has_l0c_to_ub and (path.mixed_output or fused))
        if path.msd:
            matrix = replace(matrix, useful=matrix.useful // 2)
        cube_owners = aics[:matrix.active_owners]
        if path.mixed_output or fused:
            output_owners = matrix_paired_aivs(
                stream, arch, cube_owners, both=arch.has_l0c_to_ub or path.msd or fused,
            )
        schedule_start = len(stages)
        if path.msd or path.unpack_bank:
            all_vectors = stream.aiv_core_partition or tuple(range(arch.aiv_count))
            bank_count = max(len(rows), max((p.physical_shape[0] for p in inputs
                             if p.port_name in {"weight", "weights"} and len(p.physical_shape) >= 3), default=0))
            elements = live * spec.k if path.msd else bank_count * spec.n * spec.k
            src = elements if path.msd else _ceildiv(elements, 2)
            destination = elements
            vector = ResourceWorkTerms(aiv_ops_by_dtype=(("int8", 2 * elements if path.msd
                                                         else _INT4_UNPACK_OPS_PER_BYTE * src),))
            vector_ops.extend(vector.aiv_ops_by_dtype)
            append(LeafStageSpec("split_input" if path.msd else "unpack_bank", vector,
                                 placement=(PipePlacement("aiv", all_vectors),), hbm_accesses=(
                                     _read(die, arch, src, vector=True, operand_port=activation_port if path.msd else weight_port),
                                     _write(die, arch, destination, vector=True),
                                 )))
            append(_sync_all(hw, "split_ready" if path.msd else "bank_ready"))
            if not path.workspace:
                dequant_workspace += destination
        issued, useful = ((precision, matrix.issued),), ((precision, matrix.useful),)
        cube_us = matrix.useful / (peak * 1e6)
        mte1 = matrix.mte1_bytes
        a_bytes, a_hits = matrix.activation_bytes, matrix.activation_hits
        b_bytes, b_hits = matrix.weight_bytes, matrix.weight_hits
        # An upstream weight producer can have materialized its tensor in
        # L2 before this one-strip GMM. The absence of another M strip only
        # rules out intra-kernel reuse. Keep the producer's stream visible.
        produced_weight = weight_port.present and any(
            port.port_name == weight_port.value.value and port.producer_op_id and port.producer_port_name
            for port in op.input_ports
        )
        tag_bypass = matrix.bypass_weight and not (
            produced_weight or (spec.l2_weight_cache_disable and weight_port.present)
        )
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
                params.append(_read(die, arch, amount, hits,
                                    vector=(bool(matrix.dequant_ops) and not path.mx_cast) or path.msd,
                                    bypass=tag_bypass, operand_port=operand))
        load = LeafStageSpec("load", hbm_accesses=(
            _read(die, arch, a_bytes, a_hits, operand_port=EMPTY_SLOT if path.msd else activation_port),
            _read(die, arch, b_bytes, b_hits, vector=bool(matrix.dequant_ops),
                  bypass=tag_bypass, operand_port=EMPTY_SLOT if path.unpack_bank else weight_port),
            *params), placement=(PipePlacement("mte2_aic", cube_owners),))
        if output_owners and not matrix.dequant_ops and any(a.copy_pipe == "mte2_aiv" for a in load.hbm_accesses):
            load = replace(load, placement=(*load.placement, PipePlacement("mte2_aiv", output_owners)))
        copy_modes = dict(arch.service_mode_rates_per_s)
        if half_ping_pong or mx_matrix or (matrix.dequant_ops and arch.has_ub_to_l1):
            # The controller computes addresses once per owned output tile.
            # Keep scalar dispatch separate from the independently pipelined copies.
            append(LeafStageSpec("tile_dispatch", latency_ms=matrix.owner_tiles * _TILE_OFFSET_OPS * 1_000
                                 / arch.clock_hz, stage_role=StageRole.LAUNCH))
        load_caps: list[PipeCapTerm] = []
        cold_aic = hw.cold_aic_hbm_bw(matrix.active_owners)
        cold_aic_rate = cold_aic.value if cold_aic.found else copy_modes.get("mte2_aic_dram")
        warm_aic = hw.warm_aic_mte2_bw(matrix.active_owners)
        nominal_aic_mte2 = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(matrix.active_owners))
        warm_aic_rate = min(nominal_aic_mte2, warm_aic.value) if warm_aic.found else nominal_aic_mte2
        if warm_aic.found and warm_aic_rate < nominal_aic_mte2:
            load_caps.append(PipeCapTerm("mte2_aic", warm_aic_rate / 1_000, rate_scope="chip_total"))
        aic_misses = sum(a.miss_bytes for a in load.hbm_accesses if a.copy_pipe == "mte2_aic")
        aiv_misses = sum(a.miss_bytes for a in load.hbm_accesses if a.copy_pipe == "mte2_aiv")
        total_misses = aic_misses + aiv_misses
        cold_chip_rate: float | None = None
        if matrix.dequant_ops and arch.has_ub_to_l1 and not path.mx_cast:
            # Packed B uses GM-to-UB while A goes straight to L1. The cube
            # waits for both, so the cold B path adds its own service ceiling.
            aiv_rate = copy_modes.get("mte2_aiv_dram")
            if aiv_rate and matrix.weight_bytes > matrix.weight_hits:
                antiquant_cap = _cold_antiquant_cap(hw, spec, matrix, antiquant, aiv_rate)
                load_caps.append(antiquant_cap)
                cold_chip_rate = antiquant_cap.max_rate * 1_000
        elif total_misses > 0:
            aiv_dram = copy_modes.get("mte2_aiv_dram")
            if aic_misses > 0 and aiv_misses > 0 and cold_aic_rate and aiv_dram:
                cold_chip_rate = total_misses / (aic_misses / cold_aic_rate + aiv_misses / aiv_dram)
            elif aiv_misses > 0 and aiv_dram and aic_misses == 0:
                cold_chip_rate = aiv_dram
            elif cold_aic_rate:
                cold_chip_rate = cold_aic_rate
            if cold_chip_rate:
                load_caps.append(PipeCapTerm("hbm_r", cold_chip_rate / 1_000, rate_scope="chip_total"))
        if load_caps:
            load = replace(load, caps=(*load.caps, *load_caps))
        if matrix.owner_load_bytes:
            total_load = sum(a.aligned_bytes for a in load.hbm_accesses)
            cold_frac = total_misses / total_load if total_load > 0 else 1.0
            warm_per_owner = warm_aic_rate / matrix.active_owners
            cold_per_owner = (cold_chip_rate / matrix.active_owners) if cold_chip_rate else warm_per_owner
            owner_rate = 1.0 / (cold_frac / cold_per_owner + (1.0 - cold_frac) / warm_per_owner)
            load = replace(load, latency_ms=matrix.owner_load_bytes * 1_000 / owner_rate,
                           latency_from_first_service=True)
        cube_ms = matrix.owner_issued * arch.aic_count / (peak * 1e9)
        mte1_cap = matrix_load_cap(
            hw, arch, matrix.active_owners, a_bytes=matrix.mte1_a_bytes, b_bytes=mte1 - matrix.mte1_a_bytes,
            scale_bytes=matrix.mte1_scale_bytes, transpose_b=spec.transpose_b,
        )
        cube = LeafStageSpec("cube", ResourceWorkTerms(aic_flops=issued, mte1_bytes=mte1),
                             caps=(mte1_cap,), placement=(PipePlacement("aic", cube_owners), PipePlacement("mte1", cube_owners)),
                             latency_ms=cube_ms, latency_from_first_service=True)
        pipeline: tuple[LeafStageSpec, ...] = ()
        dependencies: tuple[SyncEdge, ...] = ()
        batches = min(_MAX_PANEL_PIPELINE_BATCHES, matrix.panel_waves)
        a5_antiquant = bool(matrix.dequant_ops and arch.has_ub_to_l1)
        fp8_block_pipelined = bool(path.k_groups > 1 and path.mixed_output and arch.has_l0c_to_ub)
        a5_panel_feed = arch.has_ub_to_l1 and (
            half_ping_pong or a5_antiquant or mx_matrix or fp8_block_pipelined or batches > 1
        )
        if a5_panel_feed:
            # Each K microtile issues separate LoadData instructions for A and B.
            setup_ns = hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)
            feed_ms = 2 * matrix.l0_steps_per_tile * matrix.owner_tiles * setup_ns / 1e6
            feed = LeafStageSpec("operands_to_l0", ResourceWorkTerms(mte1_bytes=mte1), latency_ms=feed_ms,
                                 caps=(mte1_cap,), placement=(PipePlacement("mte1", cube_owners),))
            cube_only = replace(cube, work=ResourceWorkTerms(aic_flops=issued), caps=(),
                                placement=(PipePlacement("aic", cube_owners),))
        epilogue_pipelined = False
        if matrix.dequant_ops:
            available_pipes = dict(arch.pipe_rates_per_s)
            register_work = tuple(term for term in matrix.dequant_register_work if term.pipe in available_pipes)
            cast_owners = matrix_paired_aivs(stream, arch, cube_owners, both=not path.aligned_cast)
            aiv_cores = len(cast_owners)
            load = replace(load, placement=(*load.placement, PipePlacement("mte2_aiv", cast_owners)))
            register_caps = tuple(PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(aiv_cores)) / 1_000)
                                  for term in register_work)
            if path.mx_cast:
                # FP4->FP8 casts use A5 256-byte/cycle P09 SIMD cast lanes, not 64-lane ALU.
                cast_band = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
                alu_band = hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv")
                vec_rate_per_aiv = (
                    alu_band.value
                    if alu_band.found and alu_band.value > 0
                    else dict(hw.vector_peaks_tflops)["vector"] * _OPS_PER_TFLOP / arch.aiv_count
                )
                cast_rate_per_aiv = (
                    cast_band.value
                    if cast_band.found and cast_band.value > 0
                    else _ANTIQ_REGISTER_BYTES * arch.clock_hz
                )
                cast_us = matrix.dequant_bytes * 1e6 / (cast_rate_per_aiv * aiv_cores)
                equiv_ops = matrix.dequant_bytes * (vec_rate_per_aiv / cast_rate_per_aiv)
                cast_extended: tuple[PipeWorkTerm, ...] = (
                    (PipeWorkTerm("ub_write_bytes", matrix.dequant_bytes, "bytes"),)
                    if "ub_write_bytes" in available_pipes
                    else ()
                )
                cast_caps: tuple[PipeCapTerm, ...] = (
                    (PipeCapTerm("ub_write_bytes", cast_rate_per_aiv * aiv_cores / 1_000, rate_scope="chip_total"),)
                    if cast_extended
                    else ()
                )
                cast_placement: tuple[PipePlacement, ...] = (
                    (PipePlacement("aiv", cast_owners), PipePlacement("ub_write_bytes", cast_owners))
                    if cast_extended
                    else (PipePlacement("aiv", cast_owners),)
                )
                vector_work = ResourceWorkTerms(aiv_ops=equiv_ops, extended=(*register_work, *cast_extended))
                unpack = LeafStageSpec(
                    "unpack_weight", vector_work, latency_ms=cast_us / 1_000,
                    placement=cast_placement, latency_from_first_service=True,
                    caps=(*register_caps, *cast_caps),
                )
            else:
                unpack_dtype = operator_choice(_dtype(spec.dtype_a), _PRECISIONS)
                vector_work = ResourceWorkTerms(aiv_ops_by_dtype=((unpack_dtype, matrix.dequant_ops),), extended=register_work)
                vector_ops.extend(vector_work.aiv_ops_by_dtype)
                arithmetic_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
                unpack = LeafStageSpec("unpack_weight", vector_work,
                                       latency_ms=arithmetic_us * arch.aiv_count / aiv_cores / 1_000,
                                       placement=(PipePlacement("aiv", cast_owners),),
                                       latency_from_first_service=True, caps=register_caps)
            if arch.has_ub_to_l1:
                flag_ns = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(0.0)
                transfer = LeafStageSpec(
                    "weight_to_l1", ResourceWorkTerms(extended=(PipeWorkTerm("mte3_ub_l1", matrix.dequant_bytes, "bytes"),)),
                    latency_ms=matrix.panel_waves * (flag_ns / 1e6 + matrix_handoff_ms(hw, local=True)),
                    placement=(PipePlacement("mte3_ub_l1", cast_owners),),
                )
            else:
                dequant_workspace = aiv_cores * matrix.l0b
                transfer = LeafStageSpec("stage_weight_tile", ResourceWorkTerms(mte3_bytes=matrix.dequant_bytes))
            consume = (feed, cube_only) if a5_antiquant else (cube,)
            pipeline, dependencies = _panel_pipeline((load, unpack, transfer, *consume), batches)
            ub = matrix.dequant_ub_bytes
        elif fp8_block_pipelined:
            # Arch35 FP8 128x128 block-quant overlaps Cube, 32-bit L0C->UB Fixpipe,
            # and paired AIV scale-accumulate across K groups.
            fixpipe = accumulator * path.k_groups
            in_fixpipe_bytes = (
                matrix.issued
                // (2 * _align(spec.k, _CUBE_FRACTAL_BITS // _bits(precision)))
                * _ACCUMULATOR_BYTES
                * path.k_groups
            )
            _, setup_ms = matrix_fixpipe_terms(
                hw, arch, matrix.active_owners, in_bytes=in_fixpipe_bytes, out_bytes=fixpipe,
            )
            in_band = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
            out_band = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
            nominal_fix = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(matrix.active_owners))
            full_fix_rate = in_band.value * matrix.active_owners if in_band.found else nominal_fix
            fix_cap = PipeCapTerm("fixpipe", full_fix_rate / 1_000, rate_scope="chip_total")
            # Engine's fixpipe resource is calibrated to 2:1 narrowing fixpipe_out.
            # Scale 32-bit FP32->FP32 pass-through demand by out/in so service time
            # equals fixpipe / fixpipe_in while total_work keeps physical bytes.
            fix_service_scale = (
                out_band.value / in_band.value
                if in_band.found and out_band.found and in_band.value > 0
                else 1.0
            )
            fix_stage = LeafStageSpec(
                "fixpipe_to_ub",
                ResourceWorkTerms(fixpipe_bytes=fixpipe * fix_service_scale),
                placement=(PipePlacement("fixpipe", cube_owners),),
                caps=(fix_cap,),
                latency_ms=matrix.owner_tiles * path.k_groups * setup_ms,
            )
            handoff_stage = LeafStageSpec(
                "handoff_to_aiv",
                latency_ms=matrix.owner_tiles * path.k_groups * matrix_handoff_ms(hw, local=True),
                keep_empty=True,
                stage_role=StageRole.SYNC,
            )
            dequant_work = ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", _FP8_BLOCK_ACCUM_OPS * live * spec.n * path.k_groups),),
            )
            vector_ops.extend(dequant_work.aiv_ops_by_dtype)
            epilogue_us = dequant_work.vector_time_us(dict(hw.vector_peaks_tflops))
            dequant_stage = LeafStageSpec(
                "dequant_output", dequant_work, placement=(PipePlacement("aiv", output_owners),),
            )
            ub = max(ub, min(matrix.base_m, max(rows)) * matrix.base_n * _ACCUMULATOR_BYTES)
            k_batches = min(_MAX_PANEL_PIPELINE_BATCHES, max(batches, path.k_groups))
            pipeline, dependencies = _folded_panel_pipeline(
                (load, feed, cube_only, fix_stage, handoff_stage, dequant_stage), k_batches,
            )
            epilogue_pipelined = True
        elif a5_panel_feed:
            pipeline, dependencies = _panel_pipeline((load, feed, cube_only), batches)
        elif batches > 1 and not (not arch.has_l0c_to_ub and fused):
            # Arch22 GroupedMatmul double-buffers GM-to-L1 panels across K waves.
            pipeline, dependencies = _panel_pipeline((load, cube), batches)
        if pipeline:
            for index, stage in enumerate(pipeline):
                append(stage, serial=index == 0)
            edges.extend(dependencies)
        else:
            append(load)
            append(cube)
        if (fused or path.mixed_output) and not epilogue_pipelined:
            fixpipe = accumulator
            fix_cap, setup_ms = matrix_fixpipe_terms(
                hw, arch, matrix.active_owners,
                in_bytes=matrix.issued // (2 * _align(spec.k, _CUBE_FRACTAL_BITS // _bits(precision))) * _ACCUMULATOR_BYTES,
                out_bytes=accumulator,
            )
            local = arch.has_l0c_to_ub
            append(LeafStageSpec(
                "fixpipe_to_ub" if local else "fixpipe_to_gm",
                ResourceWorkTerms(fixpipe_bytes=accumulator if local else 0),
                placement=(PipePlacement("fixpipe", cube_owners),), caps=(fix_cap,),
                latency_ms=matrix.owner_tiles * setup_ms,
                hbm_accesses=() if local else (_write(die, arch, accumulator, vector=False),),
            ))
            if not local and path.mixed_output:
                dequant_workspace += 4 * matrix.base_m * matrix.base_n * len(aics) * _ACCUMULATOR_BYTES
            if not local and fused and (path.msd or not abi.aclnn_symbol.endswith("V2")):
                append(_sync_all(hw, "accumulator_ready", count=path.strips))
            else:
                append(LeafStageSpec(
                    "handoff_to_aiv", latency_ms=matrix.owner_tiles * matrix_handoff_ms(hw, local=local),
                    keep_empty=True, stage_role=StageRole.SYNC,
                ))
                if not local and fused:
                    append(_sync_all(hw, "strip_ready", count=path.strips))
            if path.mixed_output and not local:
                reload_reads: list[DirectionalHbmAccess] = [_read(die, arch, accumulator, vector=True)]
                if path.msd:
                    assist = next((p for p in inputs if p.port_name in {"weight_assist_matrix", "weight_assist"}), None)
                    if assist is not None:
                        assist_bytes = assist.physical_bytes * active_groups // len(rows)
                        reload_reads.append(_read(die, arch, assist_bytes, vector=True,
                                                  operand_port=Slot.of(PortName(assist.port_name))))
                    if activation_scale.present or spec.activation_scale_format:
                        reload_reads.append(_read(die, arch, live * _FP32_BYTES, vector=True,
                                                  operand_port=activation_scale))
                append(LeafStageSpec("reload_partials", hbm_accesses=tuple(reload_reads),
                                     placement=(PipePlacement("mte2_aiv", output_owners),)))
            if path.mixed_output:
                # Cast INT32/FP32, apply token/channel scales and narrow to output.
                operations = _DEQUANT_CAST_SCALE_NARROW_OPS + (_MSD_CORRECTION_OPS if path.msd else 0)
                vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", live * spec.n * operations),))
                vector_ops.extend(vector_work.aiv_ops_by_dtype)
                epilogue_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
                append(LeafStageSpec("dequant_output", vector_work, placement=(PipePlacement("aiv", output_owners),)))
                ub = max(ub, min(matrix.base_m, max(rows)) * matrix.base_n * _ACCUMULATOR_BYTES
                         // (2 if local else 1))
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
        vectors = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        if dequant:
            count, packed_bytes = _dequant_owners(spec, arch, live, len(rows), len(vectors))
            output_owners = vectors[:count]
            ub = max(ub, packed_bytes)
        elif not arch.has_l0c_to_ub:
            # A3's global workspace breaks the Cube→Vector pairing.
            output_owners = vectors[:min(live, len(vectors))]
        epilogue_ops = _epilogue_ops(live, width, mx_output=port.scale_plane == "e8m0_block1x32",
                                     scaled_inputs=dequant or _dtype(spec.compute_dtype) == "int8",
                                     smooth_scale=epilogue.has_smooth_scale, dequant_cast=dequant)
        read = []
        if dequant or not arch.has_l0c_to_ub:
            read.append(_read(die, arch, accumulator, vector=True, operand_port=activation_port if dequant else EMPTY_SLOT))
        if path.msd:
            assist = next((p for p in inputs if p.port_name in {"weight_assist_matrix", "weight_assist"}), None)
            assist_bytes = (assist.physical_bytes * active_groups // len(rows)
                            if assist is not None else active_groups * spec.n * _FP32_BYTES)
            read.extend((_read(die, arch, assist_bytes, vector=True, operand_port=(
                Slot.of(PortName(assist.port_name)) if assist is not None else EMPTY_SLOT)),
                _read(die, arch, live * _FP32_BYTES, vector=True, operand_port=activation_scale)))
            epilogue_ops += _MSD_CORRECTION_OPS * live * spec.n
        if dequant and spec.dtype_a == DTypeCode.INT32:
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
            append(LeafStageSpec("load_epilogue", hbm_accesses=tuple(read),
                                 placement=(PipePlacement("mte2_aiv", output_owners),)))
        sfu = hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0.0)
        aiv_cores = len(output_owners)
        sfu_ms = 2 * items * 1_000 / (sfu * aiv_cores) if sfu else 0.0
        if dequant:
            barrier_ns = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value_or(0.0)
            sfu_ms += _DEQUANT_BARRIERS * barrier_ns / 1e6
        # A5 CGMCT first publishes one dequantized value per gate/up pair.
        # Reduction for per-token quantization needs a complete row. MX
        # reduces locally in 32-element groups and has no such workspace.
        scratch = 0
        if path.paired_gate and not path.tensor_api and not mx_matrix and port.scale_plane == "per_token_fp32":
            scratch = items * _FP32_BYTES
        if dequant and arch.has_l0c_to_ub and width > _DEQUANT_FULL_WIDTH:
            scratch = items * _FP32_BYTES
        tail_ops = _SWIGLU_ROW_QUANT_OPS * items if scratch else 0
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", epilogue_ops - tail_ops),))
        vector_ops.extend(vector_work.aiv_ops_by_dtype)
        epilogue_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        append(LeafStageSpec("swiglu_quant", vector_work, latency_ms=sfu_ms, latency_from_first_service=True,
                             placement=(PipePlacement("aiv", output_owners),)))
        if scratch:
            dequant_workspace = max(dequant_workspace, scratch)
            append(LeafStageSpec("store_swiglu", hbm_accesses=(_write(die, arch, scratch, vector=True),),
                                 placement=(PipePlacement("mte3", output_owners),)))
            if not dequant:
                append(_sync_all(hw, "row_reduce_ready"))
            append(LeafStageSpec("reload_swiglu", hbm_accesses=(_read(die, arch, scratch, vector=True),),
                                 placement=(PipePlacement("mte2_aiv", output_owners),)))
            reduction = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tail_ops),))
            vector_ops.extend(reduction.aiv_ops_by_dtype)
            epilogue_us += reduction.vector_time_us(dict(hw.vector_peaks_tflops))
            append(LeafStageSpec("row_quant", reduction, placement=(PipePlacement("aiv", output_owners),)))
        ub = max(ub, min(width, _EPILOGUE_VECTOR_LANES) * _EPILOGUE_FRAGMENT_BYTES_PER_LANE)
    if output_bytes:
        separate_scale = output_bytes - port.payload_bytes if output_scale.present else 0
        writes: tuple[DirectionalHbmAccess, ...] = (_write(die, arch, output_bytes - separate_scale, vector=gated or path.mixed_output, operand_port=output_port),)
        if separate_scale:
            writes += (_write(die, arch, separate_scale, vector=gated or path.mixed_output, operand_port=output_scale),)
        store = LeafStageSpec("store", hbm_accesses=writes)
        if output_owners:
            store = replace(store, placement=(PipePlacement("mte3", output_owners),))
        if matrix and not gated and not path.mixed_output:
            fixpipe = output_bytes
            fix_cap, setup_ms = matrix_fixpipe_terms(
                hw, arch, matrix.active_owners, in_bytes=live * spec.n * _ACCUMULATOR_BYTES, out_bytes=output_bytes,
            )
            store = replace(store, caps=(fix_cap,), placement=(PipePlacement("fixpipe", cube_owners),),
                            latency_ms=matrix.owner_tiles * setup_ms)
        append(store)
    if path.strips > 1 and matrix is not None and not arch.has_l0c_to_ub:
        # The A3 split-workspace kernel alternates two slots across strips.
        # Its single-strip path retains the complete producer→consumer DAG.
        strip_stages = tuple(stages[schedule_start:])
        prefix = stages[:schedule_start]
        prefix_names = {stage.stage_id for stage in prefix}
        pipeline, dependencies = _panel_pipeline(strip_stages, min(path.strips, _MAX_PANEL_PIPELINE_BATCHES))
        stages = [*prefix, *pipeline]
        edges = [edge for edge in edges if edge.dst_stage in prefix_names]
        if prefix:
            edges.append(SyncEdge(prefix[-1].stage_id, pipeline[0].stage_id))
        edges.extend(dependencies)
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
        "MIX" if fused or path.mixed_output or path.unpack_bank or path.msd or (matrix and matrix.dequant_ops) else "AIV" if dequant else "AIC", capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
        primitive_manifest_sha256=hw.primitive_binding.manifest_sha256, upstream_source_ref=abi.upstream_source_ref,
    )
    work = ResourceWorkTerms(
        aic_flops=issued, aiv_ops=sum(stage.work.aiv_ops for stage in stages),
        aiv_ops_by_dtype=tuple(vector_ops), mte1_bytes=mte1,
        mte2_aic_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte2_aiv"),
        mte3_bytes=(sum(stage.work.mte3_bytes for stage in stages)
                    + sum(a.aligned_bytes for a in stages_access if a.copy_pipe == "mte3")),
        fixpipe_bytes=fixpipe, hbm_read_bytes=hbm_read,
        hbm_write_bytes=hbm_write, l2_bytes=hits,
        extended=tuple(term for stage in stages for term in stage.work.extended),
    )
    floor_role = "vector" if dequant else "mix" if gated or path.mixed_output else "cube"
    minimum = next((value for role, value in arch.invocation_floors_ms if role == floor_role), 0.0) if (
        stages and (mx_matrix or dequant or path.mixed_output or fused)
    ) else 0.0
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
        emitted_ports=(port,), stages=tuple(stages), sync_edges=tuple(edges), useful_flops=Metric.present(useful),
        floor=LowerBoundFloor(minimum_ms=minimum, provenance="hardware_invocation" if minimum else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, dequant_workspace),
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
