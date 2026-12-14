# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed AIV execution for vector normalization, quantization, and selection.

[Role] Lower vector, normalization, quantization, SSA, affine, and Triton AIV ops into LeafExecutionProgram.
[Invariants] Derive all arithmetic, UB residency, and DMA traffic from typed specs, port contracts, and PrimitiveTable.
[Timeouts & Locks] Pure bounded in-memory lowering with no I/O or locks.
[Side-Effect Policy] Read sealed ABI and hardware bindings only; return immutable execution programs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, floor, gcd, log2, prod, sqrt
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.affine_legalize import AffineTransfer, BitAffineLayout
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    PortName,
    SymbolName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.hbm import hbm_row_times
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    ExtendedPipeName,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
    WorkUnit,
)
from mindie_agent.sim.ir.leaf_specs import (
    TRITON_QK_NORM_ROPE_CACHE_ABI,
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    clipped_swiglu_passes,
    gdn_gate_work,
    gelu_work,
    group_quant_work,
    kda_gate_work,
    reduction_sum_work,
    rms_work,
    router_topk_work,
    sequence_right_pad_work,
    sort32_topk_work,
    split_qkv_rotary_work,
    vector_cast,
)
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    VectorOperation,
    VectorPrimitive,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.triton import (
    TRITON_BUFFER_FEATURE_FLAGS,
    VECTOR_TRITON_KERNELS,
    evaluate_triton_program,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef

_INT8_BYTES = 1
_REGBASE_INPUT_DTYPES = frozenset({"bf16", "fp16", "fp32"})
_SITU_MX_COLUMN_TILE = 256
_SITU_MX_UB_RESERVATION = 32 + 128

# CANN 9.3.0 RegbasePerf InitUBBuffer keeps X1/X2/X/gamma single-buffered,
# Y1 double-buffered, and two FP32 temporary buffers.
_REGBASE_QUEUE_DEPTH_GAMMA = 1
_REGBASE_X_QUEUES = 3
_REGBASE_QUEUE_DEPTH_Y1 = 2
_REGBASE_FP32_TMP_BUFFERS = 2


@dataclass(frozen=True, slots=True)
class _RegbaseTile:
    base_m: int
    outer_loops: int
    active_cores: int
    param_ub_bytes: int
    row_ub_bytes: int


def _regbase_tile(
    spec: VectorNormKernelSpec, dtype: str, arch: DieMicroarchSpec,
) -> _RegbaseTile:
    """Resolve RegbasePerf row partition and the work buffers per AIV."""
    rows, width = spec.rows, spec.width
    if rows < 1 or width < 1:
        raise ModelingError("ascend_native_norm_requires_positive_row_geometry")
    if dtype not in _REGBASE_INPUT_DTYPES:
        raise ModelingError(f"ascend_native_norm_regbase_dtype_unsupported:{dtype}")
    elem_bytes = dtype_bytes(dtype)
    m_per_core = (rows + arch.aiv_count - 1) // arch.aiv_count
    active_cores = (rows + m_per_core - 1) // m_per_core
    param_queues = _REGBASE_QUEUE_DEPTH_GAMMA + spec.has_bias + spec.has_smooth_scale
    param_ub_bytes = param_queues * width * elem_bytes
    row_ub_bytes = (
        _REGBASE_X_QUEUES * width * elem_bytes
        + _REGBASE_QUEUE_DEPTH_Y1 * width * _INT8_BYTES
        + _REGBASE_FP32_TMP_BUFFERS * width * _FP32_BYTES
    )
    available = max(0, arch.ub_bytes - param_ub_bytes)
    # The host clamps fullLoadBaseM to mPerCore before calculating mOuterCnt.
    base_m = int(min(available // row_ub_bytes, m_per_core))
    outer_loops = (m_per_core + base_m - 1) // base_m if base_m else 0
    return _RegbaseTile(base_m, outer_loops, active_cores, int(param_ub_bytes), int(row_ub_bytes))


# Caller citations used when projecting source evidence.
_NORM_QUANT_FUSION_PASS = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/compilation/passes/norm_quant_fusion_pass.py",
    "519038f25a5be25a1acf3cc784245036c700fb9771fa8d8fc5054d3c2bb6fa04",
)

_NORM = frozenset({"rmsnorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm"})
_RESIDUAL_NORMS = frozenset({"add_rmsnorm", "add_rmsnorm_quant"})
_QUANT = frozenset({"quantize", "add_rmsnorm_quant", "swiglu_quant"})
_GATED = frozenset({"swiglu", "swiglu_quant", "silu_mul"})
_MX_BYTES = MappingProxyType({"mxfp8": 1.0, "mxfp4": 0.5, "fp4_e2m1": 0.5, "fp4_e1m2": 0.5})
_FLAT_VARIANTS = frozenset({"cast", "constant_pad_nd"})
_FLAT_ABIS = frozenset({
    cann_symbols.Add, cann_symbols.Adds, cann_symbols.Cast, cann_symbols.Clamp, cann_symbols.Div, cann_symbols.Divs,
    cann_symbols.Mul, cann_symbols.Muls, cann_symbols.Tanh, "constant_pad_nd",
})
_KV_AFFINE_ARITHMETIC = frozenset({"mul_inverse_scale", "add_offset"})
# RoundCustom truncates, then preserves the sign of zero with Duplicate/And/Or.
_KV_ROUND_SIGN_OPS = 3
_KV_CLAMP_OPS = 2  # ClipByValueV2 issues Max and Min.
_ADD_RMS_BIAS = frozenset({"AddRmsNormBias", cann_symbols.AddRmsNormBias})
_ADD_RMS = frozenset({"AddRmsNorm", cann_symbols.AddRmsNorm, "torch_npu.npu_add_rms_norm"})
_GDN_GATING = "fused_gdn_gating_kernel"
_SPLIT_QKV_ROPE = "split_qkv_rmsnorm_mrope_kernel"
# vllm_ascend/ops/triton/fused_gdn_gating.py:72-82.
_GDN_HEAD_TILE = 8
_GDN_BATCH_TILE = 64
# triton-ascend HardwareConfig.cpp:1122-1130.
_MTE2_ISSUE_CYCLES = 50
_MTE3_ISSUE_CYCLES = 40
_VECTOR_DEPENDENCY_CYCLES = 35  # HardwareConfig::getVectorStartupLatency.
_GDN_LOAD_COUNT = 4
_GDN_STORE_COUNT = 2
_GDN_INDEX_PLANES = 4  # Batch and head offsets, flattened addresses, combined mask.
_GDN_SOFTPLUS_DEPENDENCIES = 9  # Promote, bias, beta product, exp, add, log, scale, select and decay.
_DYNAMIC_QUANT = frozenset({"torch_npu.npu_dynamic_quant", cann_symbols.DynamicQuant, cann_symbols.DynamicQuantV2})
_RMS_NORM = "torch_npu.npu_rms_norm"
_SWIGLU_QUANT = cann_symbols.SwiGluQuant
_ADD_RMS_DYNAMIC_QUANT = frozenset({cann_symbols.AddRmsNormDynamicQuant, cann_symbols.AddRmsNormDynamicQuantV2})
_GATED_LAYER_NORM = "_layer_norm_fwd_1pass_kernel_npu"
_SILU_GATE_ALU_OPS_PER_ELEMENT = 4
_FP32_BYTES = 4
_UB_BLOCK_BYTES = 32
_VECTOR_REGISTER_BYTES = 256
_MX_GROUP_WIDTH = 32
_CLIPPED_SWIGLU_ALU_PASSES = 6  # Gate/up clamps plus the ordinary SwiGLU ALU passes.
_SOFTPLUS = "aclnnSoftplus"
_SOFTPLUS_ALU_OPS = 5
_SOFTPLUS_SFU_OPS = 2
_SEARCH_SORTED_ALU_OPS_PER_PROBE = 3
_GATE_ALU_PASSES = 3  # Negate, add one, multiply by the other half.
_INT8_CAST_PASSES = 3
_SWIGLU_QUANT_UB_READ_FP32_PASSES = 11
_SWIGLU_QUANT_UB_WRITE_FP32_PASSES = 9
_SWIGLU_QUANT_UB_BYTES_PER_COLUMN = 25
_SWIGLU_QUANT_GATE_BARRIERS = 5
_SWIGLU_QUANT_ROW_BARRIERS = 8
_DEEPSELECT_HISTOGRAM_ISSUES = 6
_DEEPSELECT_FILTER_ISSUES = 5
_DEEPSELECT_COMPACT_ISSUES = 12
_DEEPSELECT_SHUFFLE_PAGE_ELEMENTS = 2048
_DEEPSELECT_SCAN_BLOCK_ELEMENTS = 16384
_DEEPSELECT_FP32_SCAN_BLOCK_ELEMENTS = 8192
_DEEPSELECT_MEDIUM_TOPK = 1024
_DEEPSELECT_LARGE_WARMUP_PAGES = 4
_DEEPSELECT_MEDIUM_WARMUP_PAGES = 3
_RMS_QUANT_X_CASTS = 4  # Two inputs, gamma and the stored residual.
_RMS_QUANT_RELOADS = 3  # Residual sum for reduce/apply, normalized values for quant.
_TILE_RMS_NARROW_CASTS = 4  # Reduce, apply, save normalized value and reload for quant.
_TILE_RMS_BARRIERS = 4
_TILE_RMS_UB_INPUT_PLANES = 3  # Activation, weight and normalized values.
_TILE_RMS_INPUT_TILE_BYTES = 32 * 1024
_TILE_SWIGLU_PIPELINE_DEPTH = 3
_TILE_SWIGLU_VECTOR_ISSUES = 9  # Exp/Add/Div/Mul, FP32 store, abs, reload/mul/cast.
_TILE_SWIGLU_STRIPE_ISSUES = 12  # Input loads, amax, inverse load, ORs and FP8 store.
_TILE_SWIGLU = "swiglu_forward_kernel_kernel"
_TILE_RMS = "norm_forward_kernel_kernel"
_FP8 = frozenset({"fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "mxfp8"})
_FP4 = frozenset({"fp4_e2m1", "fp4_e1m2", "mxfp4"})
_NVFP4_GROUP_WIDTH = 16
_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000
_BYTES_PER_GB = 1_000_000_000
_FLOPS_PER_TFLOP = 1e12
_STREAM_SLOTS = 2
_SWIGLU = frozenset({"swiglu", cann_symbols.SwiGlu, cann_symbols.ClippedSwiglu})
_STREAMING = _SWIGLU | _DYNAMIC_QUANT | _ADD_RMS_DYNAMIC_QUANT | {_RMS_NORM}
_SWIGLU_QUEUE_PLANES = 3  # Gate, up, output.
_SWIGLU_FP32_TEMP_PLANES = 2
_SWIGLU_NARROW_CASTS = 3  # Promote gate and up, narrow the output.
_SWIGLU_BARRIERS_PER_TILE = 8  # swi_glu_bf16.hpp Compute PIPE_V fences per tile.
_CACHE_LINE_BYTES = 512  # L2 cache line alignment unit in ops-nn SwiGLU / GeLU tiling.
_GELU = frozenset({cann_symbols.Gelu, f"{cann_symbols.CANN_ENTRY_PREFIX}GeluV2", "Gelu", "GeluV2"})
_GELU_ALU_OPS = 5  # gelu_dag.h: Mul, Mul, Axpy, Muls, Adds.
_GELU_SFU_OPS = 2  # gelu_dag.h: Exp, Div.
_DYNAMIC_QUANT_SPECIAL_WIDTHS = frozenset({4096, 5120, 10240})
_DYNAMIC_QUANT_SPECIAL_MIN_ROWS = 4
_DYNAMIC_QUANT_SPECIAL_MAX_ROWS = 384
_DYNAMIC_QUANT_SPECIAL_UB_ELEMS = 16384
_DYNAMIC_QUANT_RESERVED_UB = 1024
_DYNAMIC_QUANT_MULTI_ROW_SCRATCH_UB = 256 + 64 + 12 * 64 * 4
_DYNAMIC_QUANT_MULTI_ROW_SPLIT = 11
_DYNAMIC_QUANT_MULTI_ROW_SMOOTH_SPLIT = 15
_DYNAMIC_QUANT_REPEAT_ELEMS = 64
_DYNAMIC_QUANT_MAX_REPEAT_ELEMS = 255 * 64
_DYNAMIC_QUANT_MIN_ROW_LEN = 128
_DYNAMIC_QUANT_ROW_ALIGN = 8
_QUEUE_CONTROL_TRANSITIONS = 4  # Init, acquire, handoff and drain.
_ROPE_LEGACY_HEAD_DIM = 128
_ROPE_GATED_HEAD_DIM = 256
_ROPE_GATED_ROTARY_DIVISOR = 4
# Triton-Ascend backend/compiler.py defaults to 32 warps of 32 threads.
_TRITON_SIMT_THREADS = 32 * 32
_ROPE_NORM_ROTATE_DEPENDENCIES = 9
_ROPE_QKV_QUEUES = 3
_ROPE_SIMT_TOKEN_LOADS = 5
_ROPE_VECTOR_TOKEN_LOADS = 9
_VECTOR_TRITON_IDS = frozenset(kernel.value for kernel in VECTOR_TRITON_KERNELS)
_CLIPPED_SWIGLU_SFU_PASSES = 2
_DCP_FAST_MERGE_MAX_BLOCK_D = 512
_POOL_ROW_PAIR_STREAMS = 2
_QK_ROPE_ROTARY_OPS = 6
_QK_ROPE_WEIGHT_SCALE_OPS = 2
_QK_ROPE_INV_RMS_OPS = 3
_L2NORM_ALU_OPS = 2
_SOFTMAX_ALU_OPS = 2
_SOFTMAX_REDUCE_PASSES = 2
_ROPE_ROTATE_ALU_OPS = 3
_INDEX_PORT_NAMES = frozenset({
    "indices", "token_ids", "ids", "index", "slot_mapping", "offsets", "idx", "axis",
})
_INTEGER_DTYPES = frozenset({"int32", "int64", "uint32", "uint64"})
_SMALL_BINARY_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Add: ("binary", "add"),
    cann_symbols.Mul: ("binary", "mul"),
    cann_symbols.Div: ("binary", "div"),
    cann_symbols.NeTensor: ("compare", "ne"),
})
_SMALL_SCALAR_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Adds: ("binary", "add"),
    cann_symbols.Muls: ("binary", "mul"),
    cann_symbols.Divs: ("binary", "div"),
    cann_symbols.GtScalar: ("compare", "gt"),
})
_SMALL_UNARY_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Sigmoid: ("unary", "sigmoid"),
    cann_symbols.Tanh: ("unary", "tanh"),
})
_SMALL_FILL_OPS = frozenset({cann_symbols.InplaceZero, cann_symbols.InplaceFillScalar, "tensor_fill"})
_INDEXED_GATHER_OPS = frozenset({
    cann_symbols.IndexSelect, cann_symbols.Gather, cann_symbols.GatherV2, cann_symbols.Index, "embedding",
})
_INDEXED_SCATTER_OPS = frozenset({
    cann_symbols.ScatterNdUpdate, cann_symbols.InplaceIndexCopy, cann_symbols.InplaceScatter,
})
_PURE_MOVE_IMPLEMENTATIONS = frozenset({
    "constant_pad_nd", cann_symbols.Cat,
})
_SSA_EXCLUDED_VARIANTS = _NORM | _QUANT | _GATED | frozenset({
    "topk_sort", "reduce_sum", "attention_metadata", "qk_rmsnorm_rotary", "gdn_gating",
})

@dataclass(frozen=True, slots=True)
class _UbTiles:
    count: int
    ub_bytes: int
    queue_planes: int
    full_wave_fraction: float = 0.0


@dataclass(frozen=True, slots=True)
class _VectorWork:
    alu: float = 0
    reduction: int = 0
    special: int = 0
    sort: int = 0
    read: float = 0
    write: float = 0
    active_cores: int = 0
    ub_bytes: int = 0
    casts: int = 0
    ub_read: int = 0
    ub_write: int = 0
    barriers: int = 0
    flags: int = 0
    register_issues: int = 0
    quant_special: int = 0
    quant_casts: int = 0
    residual_add: int = 0
    residual_casts: int = 0
    residual_write: int = 0
    spill_bytes: int = 0
    workspace_bytes: int = 0
    parameter_reload_bytes: int = 0
    owner_dma: bool = False
    overlap_ub: bool = False
    lane_utilization: float = 1.0
    load_issues: int = 0
    store_issues: int = 0
    control_cycles: int = 0
    auxiliary_read: int = 0
    native_tiles: Slot[_UbTiles] = EMPTY_SLOT


def _compute_precision(dtype: str) -> ComputePrecision:
    match canonical_format(dtype):
        case "bool" | "uint8":
            return "int8"
        case "int32" | "int64":
            return "fp32"
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4" | "fp8_e4m3"
              | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1") as precision:
            return precision
    raise ModelingError(f"vector_compute_dtype_unsupported:{dtype}")


def _bytes_per_element(dtype: str) -> float:
    mode = canonical_format(dtype)
    return _MX_BYTES[mode] if mode in _MX_BYTES else dtype_bytes(mode)


def _separate_scales(ports: tuple[TensorPortContract, ...]) -> set[str]:
    return {port.producer_op_id for port in ports if port.port_name in {"activation_scales", "scale"}
            or port.producer_port_name in {"activation_scales", "scale"}}


def _port_bytes(ports: tuple[TensorPortContract, ...]) -> int:
    separate_scales = _separate_scales(ports)
    return sum(port.physical_bytes + (0 if port.producer_op_id in separate_scales else port.scale_bytes)
               for port in ports if not port.onchip_ub_resident)


def _swiglu_quant_work(spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv) -> _VectorWork:
    # Native dynamic SwiGluQuant (vector API) materializes the pointwise
    # intermediates and copies the FP32 result into the row quant scratch.
    arch = hw.microarch.value
    rows, width = spec.rows, spec.width
    n = rows * width
    item = _bytes_per_element(spec.input_dtype)
    owners = min(rows, arch.aiv_count)
    row_waves = ceil(rows / owners)
    aligned_width = ceil(align_up(ceil(width * item), _UB_BLOCK_BYTES) / item)
    tile_rows = max(1, arch.ub_bytes // (_SWIGLU_QUANT_UB_BYTES_PER_COLUMN * aligned_width))
    row_tiles = ceil(row_waves / tile_rows)
    smooth = spec.has_smooth_scale
    return _VectorWork(
        alu=(_GATE_ALU_PASSES + 2 + smooth) * n + rows, reduction=n - rows, special=2 * n + rows,
        read=2 * n * item + width * _FP32_BYTES * smooth,
        write=n + rows * _FP32_BYTES, active_cores=rows,
        ub_bytes=min(arch.ub_bytes, _SWIGLU_QUANT_UB_BYTES_PER_COLUMN
                     * aligned_width * min(tile_rows, row_waves)),
        casts=n * (2 * (item < _FP32_BYTES) + _INT8_CAST_PASSES),
        ub_read=ceil(n * (2 * item + _FP32_BYTES * (_SWIGLU_QUANT_UB_READ_FP32_PASSES + 2 * smooth))),
        ub_write=n * (_FP32_BYTES * (_SWIGLU_QUANT_UB_WRITE_FP32_PASSES + smooth) + 1),
        barriers=row_tiles * _SWIGLU_QUANT_GATE_BARRIERS + row_waves * (_SWIGLU_QUANT_ROW_BARRIERS + smooth),
        owner_dma=True,
    )


def _tile_quant_work(
    spec: VectorNormKernelSpec, work: _VectorWork, hw: ResolvedHardwareEnv, *, swiglu: bool,
) -> _VectorWork:
    # TileKernels holds the FP32 SwiGLU or normalized values in UB before
    # casting. The quantization pass reloads values and the per-group inverse.
    rows, width = spec.rows, spec.width
    n = rows * width
    item = ceil(_bytes_per_element(spec.input_dtype))
    group = spec.quant_group_size or _MX_GROUP_WIDTH
    groups = rows * ceil(width / group)
    scale_bytes = ({"per_token_fp32": _FP32_BYTES, "per_group_fp16": 2}.get(spec.quant_scale_plane, 1))
    alu: float
    if swiglu:
        # Two promoted BF16 halves, vexpdif, vdiv, and an FP8 cast.
        alu = (_GATE_ALU_PASSES + 1) * n + groups
        special = 2 * n
        casts = n * (1 + 2 * (item < _FP32_BYTES))
        ub_read = n * (2 * item + _FP32_BYTES) + 2 * groups * _FP32_BYTES
        ub_write = n * (_FP32_BYTES + 1) + groups * (2 * _FP32_BYTES + scale_bytes)
        barriers = 2  # Values to amax/inverse, inverse to quant.
        lanes = _VECTOR_REGISTER_BYTES // _FP32_BYTES
        issues = rows * (
            ceil(width / lanes) * (_TILE_SWIGLU_VECTOR_ISSUES + 2 * (item < _FP32_BYTES))
            + ceil(width / _VECTOR_REGISTER_BYTES) * _TILE_SWIGLU_STRIPE_ISSUES
        )
        aligned_width = align_up(width, _VECTOR_REGISTER_BYTES)
        aligned_groups = align_up(ceil(width / group), lanes)
        ub = (_TILE_SWIGLU_PIPELINE_DEPTH * aligned_width * (2 * item + 1) + aligned_width * _FP32_BYTES
              + aligned_groups * (2 * _FP32_BYTES + scale_bytes))
        tile_rows = 1
    else:
        # RMS reduction and apply read the input separately. Quantization
        # then scans the normalized tile for amax and reloads it for scaling.
        norm_item = item
        alu = work.alu + 2 * n + groups
        special = work.special + groups
        casts = n * (1 + _TILE_RMS_NARROW_CASTS * (item < _FP32_BYTES))
        ub_read = n * ((_RMS_QUANT_RELOADS + spec.has_residual_add) * item + 2 * norm_item) + groups * _FP32_BYTES
        ub_write = n * (norm_item + 1) + groups * (_FP32_BYTES + scale_bytes)
        barriers = _TILE_RMS_BARRIERS
        issues = 0
        capacity = max(1, _TILE_RMS_INPUT_TILE_BYTES // (width * item * (1 + spec.has_residual_add)))
        tile_rows = 1 << (capacity.bit_length() - 1)
        row_ub = (width * ((_TILE_RMS_UB_INPUT_PLANES + spec.has_residual_add) * item + 1)
                  + ceil(width / group) * (_FP32_BYTES + scale_bytes))
        ub = tile_rows * row_ub
    arch = hw.microarch.value
    tiles = ceil(rows / (min(rows, arch.aiv_count) * tile_rows))
    return replace(
        work, alu=alu, special=special, reduction=work.reduction + n - groups,
        casts=casts, ub_read=ub_read, ub_write=ub_write, barriers=barriers * tiles,
        register_issues=issues, ub_bytes=min(ub, arch.ub_bytes), write=work.write + groups * scale_bytes, owner_dma=True,
        overlap_ub=not swiglu,
    )


_MX_SLICE = 256
_MX_COARSE_SLICE = 2 * _MX_SLICE
_MX_RESERVED_UB = 2 * 1024
_MX_COARSE_UTILIZATION = (3, 4)
_MX_COL_BLOCK_ALIGN = 2
_NVFP4_COL_BLOCK_ALIGN = 4
_MX_SCALE_PAIR_ALIGN = 2
_MX_SCALE_BYTES = 1
_MX_INV_SCALE_BYTES = 2
_NVFP4_INV_SCALE_BYTES = 4
_MX_FP4_OUT_DB_BYTES = 1
_MX_FP8_OUT_DB_BYTES = 2
_ADD_RMS_QUEUE_PLANES = 5  # X1, X2, Y, residual and RSTD.
_MX_OCP_SCALE_OPS = 10  # Three comparisons, three selects, two subtractions, shift and pack.
_MX_FP4_OCP_FP16_EXTRA_SCALE_OPS = 2  # Zero-scale guard compare and select on FP16 OCP.
_MX_CEIL_SCALE_OPS = 23  # Clamp, reciprocal, exponent/mantissa predicates and exponent rounding.
_MX_FP4_CEIL_OPTI_SCALE_OPS = 13  # BF16 mantissa carry add/mask exponent selection and reciprocal.
_MX_FP4_CEIL_FULL_SCALE_OPS = 20  # FP32 scale-alg=2 multiply, exponent/mantissa ceil and pack.
_NVFP4_SCALE_ALU_OPS = 5  # Nonzero/NaN compare, low-bound max, 1/6 multiply and NaN select.
_NVFP4_SCALE_CASTS = 3  # B16->FP32 amax, FP32->FP8 E4M3FN scale, FP8->FP32 dequant for reciprocal.
_NVFP4_ELEM_CASTS = 3  # Input->FP32, FP32->BF16 sticky-rounded narrow, BF16->FP4x2 packed cast.
_MX_FP4_FP16_BASE_CASTS = 3  # FP16->FP32 promote, FP32->BF16 narrow, BF16->FP4x2 packed cast.
_NVFP4_SCALE_COMPACT_ALU_OPS = 8  # Odd/unaligned row-col address math, mask compare and zero-pad select.
_MX_EXP_FP16_OCP_OPS = 4  # Invalid mask, compare, BF16 exponent mask and select.
_NVFP4_EXP_OPS = 2  # Abs-bit mask and finite/Inf NaN filter compare.
_NVFP4_STICKY_ROUND_OPS = 4  # Low-bit mask, nonzero compare, sticky OR and select before BF16 cast.
_MX_FP4_FP32_ROUND_OPS = 6  # FP32 boundary scaling/truncation adjustment before BF16->FP4 cast.
_MX_FP4_BF16_PACK_INTERLEAVE_OPS = 1  # Even/odd BF16 interleave before paired FP4x2 cast.
_MX_FP4_WIDE_PACK_INTERLEAVE_OPS = 3  # FP32->BF16 register pack plus two interleave passes.
_NVFP4_PACK_MERGE_OPS = 2.5  # Odd/even BF16 merge OR (0.5) plus NaN compare and 6.0 clamp select (2).
_MX_COMPUTE_BARRIERS = 2  # MaxExp -> Scale -> Data PIPE_V fences per UB tile.
_MX_COPYOUT_FLAGS = 2  # Out payload and scale V->MTE3 handoffs per UB tile.
_MX_QUEUE_PLANES = 3  # Input, payload and paired scale queues.
_MX_SCALE_PORT_NAMES = frozenset({"activation_scales", "scale", "scales", "mx_scale", "mxscale"})
_MX_FP4_ELEMS_PER_BYTE = 2


@dataclass(frozen=True, slots=True)
class _MxGrid:
    active: int
    owner_rows: int
    owner_columns: int
    row_tiles: int = 1
    col_tiles: int = 1
    slice_size: int = _MX_SLICE


def _mx_grid(
    rows: int, width: int, cores: int, *, group_size: int = _MX_GROUP_WIDTH, nvfp4: bool = False,
) -> _MxGrid:
    """Arch35 DynamicMxQuant tail axis (ops-nn, dynamic_mx_quant_tail_axis_tiling_arch35.cpp)."""
    if min(rows, width, cores, group_size) <= 0:
        raise ModelingError("dynamic_mx_quant_requires_positive_geometry")
    # The host bisects 512-element stripes when a coarse grid would fill at
    # most three quarters of the device. Both grid axes are independently tiled.
    coarse = _MX_COARSE_SLICE
    threshold, denominator = _MX_COARSE_UTILIZATION
    stripe = _MX_SLICE if denominator * rows * ceil(width / coarse) <= threshold * cores else coarse
    columns = ceil(width / stripe)
    budget = max(1, min(cores, rows * columns))
    factors = range(1, ceil(sqrt(budget)) + 1)
    candidates = set(factors) | {budget // divisor for divisor in factors}
    sizes: list[tuple[int, int, int, int]] = []
    for row_cuts in candidates:
        column_cuts = max(1, budget // row_cuts)
        if row_cuts > rows or column_cuts > columns:
            continue
        height, span = ceil(rows / row_cuts), ceil(columns / column_cuts)
        if nvfp4:
            # NVFP4 compares actual block16 work per core, aligning unaligned rows to 4 blocks.
            col_tiles = ceil(columns / span)
            max_col_len = width if col_tiles == 1 else span * stripe
            max_col_blocks = ceil(max_col_len / group_size)
            if max_col_len % group_size != 0:
                max_col_blocks = align_up(max_col_blocks, _NVFP4_COL_BLOCK_ALIGN)
            delta = height * max_col_blocks
        else:
            # Minimize the work difference between head and tail cores, then
            # prefer a cut along rows. A partially filled grid has an idle tail.
            tail_rows = height if rows % row_cuts == 0 else rows % height
            tail_cols = span if columns % column_cuts == 0 else columns % span
            tail = tail_rows * tail_cols if row_cuts * column_cuts == budget else 0
            delta = height * span - tail
        sizes.append((delta, column_cuts, height, span))
    if not sizes:
        raise ModelingError("dynamic_mx_quant_no_grid_factorization")
    _, _, height, span = min(sizes)
    row_tiles = ceil(rows / height)
    col_tiles = ceil(columns / span)
    return _MxGrid(row_tiles * col_tiles, height, min(span * stripe, width), row_tiles, col_tiles, stripe)


def _mx_ub_tiles(
    grid: _MxGrid, item: int, *, is_fp4: bool, group_size: int, nvfp4: bool, ub: int,
) -> _UbTiles:
    # Double-buffered input, output, scale, maxima and inverse scale buffers in UB.
    # FP4 stores 0.5 B/elem (1 B double-buffered); NVFP4 uses 16-elem groups and FP32 reciprocals.
    out_db_bytes = _MX_FP4_OUT_DB_BYTES if is_fp4 else _MX_FP8_OUT_DB_BYTES
    inv_scale_bytes = _NVFP4_INV_SCALE_BYTES if nvfp4 else _MX_INV_SCALE_BYTES
    blocks_per_slice = _MX_SLICE // group_size
    slice_ub = (
        _MX_SLICE * (_STREAM_SLOTS * item + out_db_bytes)
        + blocks_per_slice * _STREAM_SLOTS * (item + _MX_SCALE_BYTES + inv_scale_bytes)
    )
    blocks = ((ub - _MX_RESERVED_UB) // slice_ub) * blocks_per_slice
    if blocks <= 0:
        raise ModelingError("dynamic_mx_quant_ub_exhausted")
    data_per_block = group_size * (_STREAM_SLOTS * item + out_db_bytes)
    meta_per_block = _STREAM_SLOTS * (item + inv_scale_bytes)
    allocated = (
        blocks * (data_per_block + meta_per_block)
        + _STREAM_SLOTS * align_up(blocks, _VECTOR_REGISTER_BYTES // _MX_INV_SCALE_BYTES) * _MX_SCALE_BYTES
    )
    groups = ceil(grid.owner_columns / group_size)
    col_loops = ceil(groups / blocks)
    col_align = _NVFP4_COL_BLOCK_ALIGN if nvfp4 else _MX_COL_BLOCK_ALIGN
    groups_per_tile = align_up(ceil(groups / col_loops), col_align)
    rows_per_ub = blocks // groups_per_tile
    if rows_per_ub <= 0:
        raise ModelingError("dynamic_mx_quant_ub_exhausted")
    row_tiles = ceil(grid.owner_rows / rows_per_ub)
    return _UbTiles(row_tiles * col_loops, allocated, _MX_QUEUE_PLANES)


def _is_arch35_mx_tail(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> bool:
    if (op.abi_binding.implementation_id != cann_symbols.DynamicMxQuant
            or hw.soc_arch != "A5" or spec.rows <= 0 or spec.width <= 0):
        return False
    out_fmt = canonical_format(spec.output_dtype)
    if out_fmt in _FP8:
        return spec.quant_group_size in {0, _MX_GROUP_WIDTH}
    if out_fmt in _FP4:
        return spec.quant_group_size in {0, _MX_GROUP_WIDTH, _NVFP4_GROUP_WIDTH}
    return False


@dataclass(frozen=True, slots=True)
class _MxTailCounts:
    exp_ops: float
    reduce_ops: int
    scale_alu_ops: float
    scale_sfu_ops: float
    cast_ops: float
    cast_elem_bytes: int
    cast_dtype: ComputePrecision
    pack_ops: float
    nvfp4_compact: bool


def _mx_tail_counts(
    rows: int, width: int, in_fmt: str, in_item: int,
    *, is_fp4: bool, is_nvfp4: bool, use_ceil: bool, group_size: int,
    groups_per_row: int, scale_bytes_default: int, payload_bytes_default: int,
) -> _MxTailCounts:
    """Derive itemized Arch35 DynamicMxQuant tail-axis ALU/SFU/reduce/cast/pack counts."""
    n = rows * width
    groups = rows * groups_per_row
    if is_nvfp4:
        exp_ops: float = _NVFP4_EXP_OPS * n
    elif in_fmt == "fp16" and not use_ceil:
        exp_ops = _MX_EXP_FP16_OCP_OPS * n
    else:
        exp_ops = n + (groups if in_fmt == "fp32" and not use_ceil else 0)
    reduce_ops = max(0, n - groups)
    nvfp4_compact = is_nvfp4 and (
        width % group_size != 0 or (width != group_size and groups_per_row % _MX_SCALE_PAIR_ALIGN != 0)
    )
    if is_nvfp4:
        scale_alu_ops: float = _NVFP4_SCALE_ALU_OPS * groups + (1 + _NVFP4_STICKY_ROUND_OPS) * n
        if nvfp4_compact:
            scale_alu_ops += _NVFP4_SCALE_COMPACT_ALU_OPS * scale_bytes_default
        scale_sfu_ops: float = groups + (scale_bytes_default if nvfp4_compact else 0)
        return _MxTailCounts(
            exp_ops, reduce_ops, scale_alu_ops, scale_sfu_ops,
            _NVFP4_ELEM_CASTS * n + _NVFP4_SCALE_CASTS * groups, _FP32_BYTES, "fp32",
            _NVFP4_PACK_MERGE_OPS * n + payload_bytes_default, nvfp4_compact,
        )
    if is_fp4:
        if use_ceil:
            per_group = _MX_FP4_CEIL_OPTI_SCALE_OPS if in_fmt == "bf16" else _MX_FP4_CEIL_FULL_SCALE_OPS
        else:
            per_group = _MX_OCP_SCALE_OPS + (_MX_FP4_OCP_FP16_EXTRA_SCALE_OPS if in_fmt == "fp16" else 0)
        wide_round = _MX_FP4_FP32_ROUND_OPS * n if in_fmt in {"fp16", "fp32"} else 0
        scale_alu_ops = per_group * groups + n + wide_round
        if in_fmt == "bf16":
            return _MxTailCounts(
                exp_ops, reduce_ops, scale_alu_ops, 0.0, float(n), in_item, "bf16",
                _MX_FP4_BF16_PACK_INTERLEAVE_OPS * n + payload_bytes_default, False,
            )
        cast_ops = (
            float(n * (_MX_FP4_FP16_BASE_CASTS + (not use_ceil)) + (groups if use_ceil else 0))
            if in_fmt == "fp16"
            else float(2 * n)
        )
        return _MxTailCounts(
            exp_ops, reduce_ops, scale_alu_ops, 0.0, cast_ops, _FP32_BYTES, "fp32",
            _MX_FP4_WIDE_PACK_INTERLEAVE_OPS * n + payload_bytes_default, False,
        )
    per_group = _MX_CEIL_SCALE_OPS if use_ceil else _MX_OCP_SCALE_OPS
    fp16 = in_fmt == "fp16"
    cast_ops = float(
        n * (1 + (in_item < _FP32_BYTES) + fp16 + (fp16 and not use_ceil))
        + groups * (use_ceil and in_item < _FP32_BYTES)
    )
    return _MxTailCounts(
        exp_ops, reduce_ops, per_group * groups + n, 0.0, cast_ops, _FP32_BYTES, "fp32", 0.0, False,
    )


def _mx_tail_write_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, die: int, owners: tuple[int, ...],
    payload_bytes_default: int, scale_bytes_default: int,
    write_caps: tuple[PipeCapTerm, ...], write_setup_ms: float,
) -> list[LeafStageSpec]:
    active = len(owners)
    placement = (PipePlacement("mte3", owners),)
    write_stages: list[LeafStageSpec] = []
    if op.output_ports:
        live_outputs = tuple(port for port in op.output_ports if not port.onchip_ub_resident)
        scale_ports = tuple(
            port for port in live_outputs
            if port.port_name in _MX_SCALE_PORT_NAMES or port.dtype == DTypeCode.FP8_E8M0
        )
        payload_ports = tuple(port for port in live_outputs if port not in scale_ports)
        if payload_ports and (payload_size := sum(port.physical_bytes for port in payload_ports)) > 0:
            out_stage = _operand_dma("out_write", "write", payload_size, payload_ports, hw, die, active,
                                     stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(out_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        if scale_ports and (scale_size := sum(port.physical_bytes for port in scale_ports)) > 0:
            scale_stage = _operand_dma("scale_write", "write", scale_size, scale_ports, hw, die, active,
                                       stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        elif live_outputs:
            embedded_scales = sum(port.scale_bytes for port in payload_ports)
            scale_size = embedded_scales if embedded_scales > 0 else scale_bytes_default
            scale_stage = _dma_stage("scale_write", "write", scale_size, hw, die, active,
                                     Slot.of(PortName("activation_scales")), stage_role=StageRole.DMA_WRITE)
            write_stages.append(replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms))
        return write_stages
    out_stage = _dma_stage("out_write", "write", payload_bytes_default, hw, die, active,
                           Slot.of(PortName("payload")), stage_role=StageRole.DMA_WRITE)
    scale_stage = _dma_stage("scale_write", "write", scale_bytes_default, hw, die, active,
                             Slot.of(PortName("activation_scales")), stage_role=StageRole.DMA_WRITE)
    return [
        replace(out_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms),
        replace(scale_stage, caps=write_caps, placement=placement, latency_ms=write_setup_ms),
    ]


def _mx_tail_program(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
    """[Cohesive-Pipeline] Explicitly staged Arch35 DynamicMxQuant tail-axis lowering for MXFP8, MXFP4 and NVFP4."""
    abi = op.abi_binding
    arch = hw.microarch.value
    die = op.occurrence_key[2]
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    installed = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    in_fmt = canonical_format(spec.input_dtype)
    out_fmt = canonical_format(spec.output_dtype)
    is_fp4 = out_fmt in _FP4
    is_nvfp4 = is_fp4 and spec.quant_group_size == _NVFP4_GROUP_WIDTH
    if in_fmt not in _REGBASE_INPUT_DTYPES:
        raise ModelingError(f"dynamic_mx_quant_input_dtype_unsupported:{in_fmt}")
    if is_nvfp4 and in_fmt == "fp32":
        raise ModelingError("nvfp4_requires_half_or_bf16_input")
    group_size = _NVFP4_GROUP_WIDTH if is_nvfp4 else _MX_GROUP_WIDTH
    attrs = op.logical_attrs.abi
    use_ceil = (not is_nvfp4) and attrs.present and attrs.value.mx_scale_alg.text_or("") == "ceil"

    rows, width = spec.rows, spec.width
    n = rows * width
    in_item = ceil(_bytes_per_element(in_fmt))
    groups_per_row = ceil(width / group_size)
    scale_bytes_default = rows * align_up(groups_per_row, _MX_SCALE_PAIR_ALIGN)
    payload_bytes_default = rows * ceil(width / _MX_FP4_ELEMS_PER_BYTE) if is_fp4 else rows * width
    read_bytes_default = n * in_item

    grid = _mx_grid(rows, width, len(installed), group_size=group_size, nvfp4=is_nvfp4)
    owners = installed[:grid.active]
    active = len(owners)
    tiles = _mx_ub_tiles(grid, in_item, is_fp4=is_fp4, group_size=group_size, nvfp4=is_nvfp4, ub=arch.ub_bytes)
    lane_utilization = n / (grid.active * grid.owner_rows * grid.owner_columns)
    counts = _mx_tail_counts(
        rows, width, in_fmt, in_item,
        is_fp4=is_fp4, is_nvfp4=is_nvfp4, use_ceil=use_ceil, group_size=group_size,
        groups_per_row=groups_per_row, scale_bytes_default=scale_bytes_default,
        payload_bytes_default=payload_bytes_default,
    )

    peaks = dict(hw.vector_peaks_tflops)
    precision: ComputePrecision = _compute_precision(spec.compute_dtype)
    base_peak = peaks[precision] if precision in peaks else peaks["vector"]

    def mx_compute_stage(
        stage_id: str, count: float, primitive: PrimitiveId, metric: str,
        *, stage_dtype: ComputePrecision = precision, cast_bytes: int = 0,
    ) -> LeafStageSpec:
        stage_peak = base_peak
        if stage_dtype in peaks:
            stage_peak = peaks[stage_dtype]
        service_per_s = stage_peak * _FLOPS_PER_TFLOP / arch.aiv_count
        band = hw.primitive_band(primitive, metric)
        if band.found and band.value > 0:
            rate = band.value / cast_bytes if cast_bytes else band.value
            service_per_s = min(service_per_s, rate)
        service_per_ms = service_per_s * (peaks["vector"] / stage_peak) / 1_000
        chip_service = arch.resolve_chip_rate(service_per_ms, "per_aiv", active_units=Slot.of(active))
        chip_service *= lane_utilization
        return LeafStageSpec(
            stage_id,
            ResourceWorkTerms(aiv_ops_by_dtype=((stage_dtype, count),)),
            caps=(PipeCapTerm("aiv", chip_service, rate_scope="chip_total"),),
            placement=(PipePlacement("aiv", owners),),
        )

    p01_read = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s")
    p01_write = hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s")
    p04_store = hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv")
    p04_setup_ns = hw.primitive_band("P04_mte3_store", "setup_ns").value_or(0.0)
    flag_default_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    flag_mte2_v_ns = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns").value_or(flag_default_ns)
    flag_v_mte3_ns = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns").value_or(flag_default_ns)
    barrier_band = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier_band.value if barrier_band.found else (_NS_PER_S / arch.clock_hz if arch.clock_hz else 0.0)

    read_bytes = _port_bytes(op.input_ports) if op.input_ports else read_bytes_default
    read_stages: list[LeafStageSpec] = []
    if read_bytes > 0:
        if op.input_ports:
            read_stage = _operand_dma("read", "read", read_bytes, op.input_ports, hw, die, active,
                                      stage_role=StageRole.DMA_READ)
        else:
            read_stage = _dma_stage("read", "read", read_bytes, hw, die, active,
                                    Slot.of(PortName("x")), stage_role=StageRole.DMA_READ)
        mte2_cap = PipeCapTerm("mte2_aiv", arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(active)) / 1_000)
        hbm_r_caps: tuple[PipeCapTerm, ...] = (
            (PipeCapTerm("hbm_r", min(arch.hbm_read_gbps * _BYTES_PER_GB, p01_read.value) / 1_000),)
            if p01_read.found and p01_read.value > 0
            else ()
        )
        read_stages.append(replace(
            read_stage, caps=(mte2_cap, *hbm_r_caps), placement=(PipePlacement("mte2_aiv", owners),),
        ))

    compute_stages: list[LeafStageSpec] = []
    if counts.exp_ops > 0:
        compute_stages.append(mx_compute_stage("mx_exp", counts.exp_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))
    if counts.reduce_ops > 0:
        compute_stages.append(mx_compute_stage(
            "mx_absmax_reduce", float(counts.reduce_ops), "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv",
        ))
    if counts.scale_alu_ops > 0:
        compute_stages.append(mx_compute_stage("mx_scale", counts.scale_alu_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))
    if counts.scale_sfu_ops > 0:
        compute_stages.append(mx_compute_stage("mx_scale_sfu", counts.scale_sfu_ops, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv"))
    if counts.cast_ops > 0:
        compute_stages.append(mx_compute_stage(
            "mx_cast", counts.cast_ops, "P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv",
            stage_dtype=counts.cast_dtype, cast_bytes=counts.cast_elem_bytes,
        ))
    if counts.pack_ops > 0:
        compute_stages.append(mx_compute_stage("mx_fp4_pack", counts.pack_ops, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"))

    odd_zero_pad = (in_fmt == "fp32") or ((not is_nvfp4) and (groups_per_row % _MX_SCALE_PAIR_ALIGN != 0))
    tile_barriers = _MX_COMPUTE_BARRIERS + int(counts.nvfp4_compact)
    per_tile_sync_ns = (
        flag_mte2_v_ns
        + _MX_COPYOUT_FLAGS * flag_v_mte3_ns
        + (flag_default_ns if odd_zero_pad else 0.0)
        + tile_barriers * barrier_ns
    )
    if per_tile_sync_ns > 0.0:
        compute_stages.append(LeafStageSpec(
            "mx_sync",
            latency_ms=tiles.count * per_tile_sync_ns / _NS_PER_MS,
            placement=(PipePlacement("aiv", owners),),
            keep_empty=True,
        ))

    mte3_nominal = arch.chip_pipe_rate("mte3", active_units=Slot.of(active))
    mte3_rate = (
        min(mte3_nominal, p04_store.value * active)
        if p04_store.found and p04_store.value > 0
        else mte3_nominal
    ) / 1_000
    hbm_w_caps: tuple[PipeCapTerm, ...] = (
        (PipeCapTerm("hbm_w", min(arch.hbm_write_gbps * _BYTES_PER_GB, p01_write.value) / 1_000),)
        if p01_write.found and p01_write.value > 0
        else ()
    )
    write_caps: tuple[PipeCapTerm, ...] = (PipeCapTerm("mte3", mte3_rate), *hbm_w_caps)
    write_stages = _mx_tail_write_stages(
        op, hw, die, owners, payload_bytes_default, scale_bytes_default,
        write_caps, tiles.count * p04_setup_ns / _NS_PER_MS,
    )

    body_stages = (*read_stages, *compute_stages, *write_stages)
    accesses = tuple(access for stage in body_stages for access in stage.hbm_accesses)
    hit = sum(access.hit_bytes for access in accesses)
    read_copy = sum(access.aligned_bytes for access in accesses if access.direction == "read")
    write_copy = sum(access.aligned_bytes for access in accesses if access.direction == "write")
    read_dram = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == "read"))
    total_write = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == "write"))
    precision_work: dict[ComputePrecision, float] = {}
    for stage in compute_stages:
        for dtype, amount in stage.work.aiv_ops_by_dtype:
            precision_work[dtype] = precision_work.get(dtype, 0.0) + amount
    total = ResourceWorkTerms(
        aiv_ops=sum(precision_work.values()), aiv_ops_by_dtype=tuple(precision_work.items()),
        mte2_aiv_bytes=read_copy, mte3_bytes=write_copy,
        hbm_read_bytes=read_dram, hbm_write_bytes=total_write, l2_bytes=hit,
    )

    clock = arch.nominal_clock_hz or arch.clock_hz
    cycle_ms = 1_000 / clock if clock else 0.0
    queue_entries = _STREAM_SLOTS * tiles.queue_planes
    handoff = _MTE2_ISSUE_CYCLES + _MTE3_ISSUE_CYCLES + 2 * _VECTOR_DEPENDENCY_CYCLES
    queue_cycles = queue_entries * _QUEUE_CONTROL_TRANSITIONS * handoff
    prologue: tuple[LeafStageSpec, ...] = (
        (LeafStageSpec("aiv_prologue", latency_ms=queue_cycles * cycle_ms, keep_empty=True),)
        if queue_cycles
        else ()
    )

    pipelined = bool(
        tiles.count > 1 and read_stages and compute_stages and write_stages
        and not (
            any(event.wait_stage for event in stream.wait_events)
            or any(event.signal_stage for event in stream.signal_events)
        )
    )
    edges = tuple(SyncEdge(first.stage_id, second.stage_id) for first, second in pairwise(body_stages))
    waves = (
        (_vector_wave(tuple(read_stages), tuple(compute_stages), tuple(write_stages), edges, tiles),)
        if pipelined
        else ()
    )
    prologue_edges = tuple(SyncEdge(first.stage_id, second.stage_id) for first, second in pairwise(prologue))
    if prologue and body_stages and not waves:
        edges = (SyncEdge(prologue[-1].stage_id, body_stages[0].stage_id), *edges)

    hbm_us = _directional_hbm_us(arch, read_dram, total_write)
    compute_us = total.vector_time_us(peaks)
    capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
    bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
        abi.aclnn_symbol, "AIV", capture, bound, hw.primitive_binding.manifest_sha256,
        abi.upstream_source_ref,
    )
    floor_ms = _vector_invocation_floor_ms(arch) if body_stages else 0.0
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage, stream,
        emitted_ports=op.output_ports, stages=prologue if waves else (*prologue, *body_stages),
        sync_edges=prologue_edges if waves else (*prologue_edges, *edges), tile_waves=waves,
        floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="hardware_invocation" if floor_ms else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes,
            ub_peak_bytes=tiles.ub_bytes,
            l2_hit_bytes=hit, l2_miss_bytes=read_copy + write_copy - hit,
            hbm_read_bytes=read_dram, hbm_write_bytes=total_write,
        ),
    )


def _dynamic_quant_a3_cores(spec: VectorNormKernelSpec, op: PhysicalKernelOp, arch: DieMicroarchSpec) -> int:
    """Pack-before-split core count from ops-nn dynamic_quant_tiling.cpp (A2/A3 without group_index)."""
    rows, width = spec.rows, spec.width
    cores = (
        len(op.stream_overlap.value.aiv_core_partition)
        if op.stream_overlap.present and op.stream_overlap.value.aiv_core_partition
        else arch.aiv_count
    )
    if (canonical_format(spec.output_dtype) == "int8"
            and width in _DYNAMIC_QUANT_SPECIAL_WIDTHS
            and _DYNAMIC_QUANT_SPECIAL_MIN_ROWS <= rows <= _DYNAMIC_QUANT_SPECIAL_MAX_ROWS):
        rows_per_ub = min(_DYNAMIC_QUANT_SPECIAL_UB_ELEMS // width, rows)
        row_loops = ceil(rows / rows_per_ub)
        loops_per_core = ceil(row_loops / cores)
        return ceil(row_loops / loops_per_core)
    usable_ub = arch.ub_bytes - _DYNAMIC_QUANT_RESERVED_UB - _DYNAMIC_QUANT_MULTI_ROW_SCRATCH_UB
    split = _DYNAMIC_QUANT_MULTI_ROW_SMOOTH_SPLIT if spec.has_smooth_scale else _DYNAMIC_QUANT_MULTI_ROW_SPLIT
    max_ub_len = min(
        usable_ub // split // _DYNAMIC_QUANT_REPEAT_ELEMS * _DYNAMIC_QUANT_REPEAT_ELEMS,
        _DYNAMIC_QUANT_MAX_REPEAT_ELEMS,
    )
    if _DYNAMIC_QUANT_MIN_ROW_LEN <= width <= max_ub_len and width % _DYNAMIC_QUANT_ROW_ALIGN == 0:
        rows_per_ub = min(max_ub_len // width, rows)
        row_loops = rows // rows_per_ub
        per_core_loop = row_loops // cores
        core_num = (row_loops if row_loops > 0 else 1) if per_core_loop < 1 else row_loops // per_core_loop
        return min(cores, core_num)
    return min(cores, rows)


def _quant_work(spec: VectorNormKernelSpec) -> tuple[int, int, int, int]:
    rows, width = spec.rows, spec.width
    plane = spec.quant_scale_plane
    mx = plane == "e8m0_block1x32" or canonical_format(spec.output_dtype) in _MX_BYTES
    groups = rows * ceil(width / (32 if mx else spec.quant_group_size or width)) if width else 0
    if plane == "per_channel_fp32":
        return 2 * rows * width, 0, 4 * width, 0
    if mx or plane in {"per_group_fp16", "per_token_fp32"} or spec.quant_group_size or spec.active_rows.present:
        # Absolute value, group maximum, reciprocal scale, multiply, conversion.
        scale_bytes = rows * align_up(ceil(width / 32), 2) if mx else groups * (2 if plane == "per_group_fp16" else 4)
        if spec.active_rows.present:
            group_size = _MX_GROUP_WIDTH if mx else spec.quant_group_size
            alu, reduction = group_quant_work(spec.active_rows.value, width, group_size)
            return alu, reduction, 0, scale_bytes
        return 3 * rows * width + groups, rows * width - groups, 0, scale_bytes
    return rows * width, 0, 0, 0


def _flat_stream(spec: VectorNormKernelSpec, implementation: str) -> bool:
    return spec.kv_pointwise_kind.present or spec.variant in _FLAT_VARIANTS or implementation in _FLAT_ABIS


def _norm_work(spec: VectorNormKernelSpec, op: PhysicalKernelOp, implementation: str) -> _VectorWork:
    rows, width = spec.rows, spec.width
    n = rows * width
    item = _bytes_per_element(spec.input_dtype)
    gated = implementation == _GATED_LAYER_NORM
    layernorm = spec.variant == "layernorm" or gated
    add_rms_bias = implementation in _ADD_RMS_BIAS
    residual = spec.has_residual_add or spec.variant in _RESIDUAL_NORMS or add_rms_bias or implementation in _ADD_RMS
    # Compiled inputs describe graph edges and omit model weights.
    weightless = gated and not op.inputs and tuple(port.port_name for port in op.input_ports) == ("x", "z")
    weighted = spec.has_norm_weight and not weightless
    alu, reduction, special = rms_work(
        rows, width, weighted=weighted, bias=spec.has_bias, residual=residual, layernorm=layernorm,
        weight_offset=spec.has_norm_weight_offset or spec.variant == SpecializedVectorAbi.UNIT_OFFSET_RMS,
    )
    if gated:
        # SiLU(z) times the normalized activation.
        alu += _SILU_GATE_ALU_OPS_PER_ELEMENT * n
        special += n
    read = width * item * (weighted + spec.has_bias) + n * item * (1 + residual + gated)
    write = n * _bytes_per_element(spec.output_dtype) + n * item * residual
    if add_rms_bias:
        write += rows * dtype_bytes("fp32")
    return _VectorWork(alu, reduction, special, read=read, write=write)


def _deepselect(spec: VectorNormKernelSpec, hw: ResolvedHardwareEnv) -> _VectorWork:
    if not spec.deepselect_topk.present:
        raise ValueError("deepselect_requires_work_witness")
    topk = spec.deepselect_topk.value
    precision = canonical_format(spec.input_dtype)
    microarch = hw.microarch
    if not microarch.present or not microarch.value.simt_supported or precision not in {"bf16", "fp32"}:
        raise ValueError("deepselect_requires_a5_bf16_or_fp32")
    lengths = topk.valid_lengths
    if len(lengths) != spec.rows or any(length > spec.width for length in lengths) or not 0 < spec.top_k <= spec.width:
        raise ValueError("deepselect_invalid_row_geometry")
    witness = topk.work_witness
    element_bytes = int(dtype_bytes(precision))
    selected = sum(min(spec.top_k, length) for length in lengths)
    read = sum(lengths) * element_bytes
    write = selected * (4 * ("indices" in topk.output_modes) + element_bytes * ("values" in topk.output_modes))
    if witness.output_write_bytes not in {0, write} or (witness.input_read_bytes and witness.input_read_bytes < read):
        raise ValueError("deepselect_byte_witness_mismatch")
    # The first scan visits all valid inputs. The witness gives candidate visits
    # for lower-byte refinement. Sorted output also needs a local ordering pass.
    scans = sum(lengths) + sum(sum(counts) for counts in witness.candidates_by_pass)
    if topk.sort_policy == "sorted":
        scans += sum(n * (n - 1).bit_length() for length in lengths if (n := min(spec.top_k, length)))
    # A masked histogram reads two value vectors per round. Each streaming
    # block additionally filters the new pages and compacts the candidate
    # positions. The witness supplies value-dependent refinement visits.
    lanes = _VECTOR_REGISTER_BYTES // element_bytes
    warmup_pages = (2 if spec.top_k <= _DEEPSELECT_MEDIUM_TOPK // 2 else _DEEPSELECT_MEDIUM_WARMUP_PAGES
                    if spec.top_k <= _DEEPSELECT_MEDIUM_TOPK else _DEEPSELECT_LARGE_WARMUP_PAGES)
    warmup_elements = warmup_pages * _DEEPSELECT_SHUFFLE_PAGE_ELEMENTS
    block = _DEEPSELECT_SCAN_BLOCK_ELEMENTS if precision == "bf16" else _DEEPSELECT_FP32_SCAN_BLOCK_ELEMENTS
    issues = 0
    for row, length in enumerate(lengths):
        if length <= spec.top_k:
            continue
        warmup = min(length, warmup_elements)
        streamed = length - warmup
        refinement = sum(counts[row] for counts in witness.candidates_by_pass)
        selected = warmup + refinement + (spec.top_k if streamed else 0)
        issues += (
            _DEEPSELECT_HISTOGRAM_ISSUES * (ceil(length / (2 * lanes)) + ceil(selected / (2 * lanes)))
            + _DEEPSELECT_FILTER_ISSUES * ceil(streamed / lanes)
            + _DEEPSELECT_COMPACT_ISSUES * ceil(selected / lanes)
            + ceil(streamed / block)
        )
    ub = microarch.value.ub_bytes
    return _VectorWork(sort=scans, read=witness.input_read_bytes or read, write=write,
                       active_cores=sum(length > 0 for length in lengths), ub_bytes=ub if scans else 0,
                       register_issues=issues, owner_dma=True)


def _add_rms_tiles(spec: VectorNormKernelSpec, arch: DieMicroarchSpec) -> Slot[_UbTiles]:
    # ops-nn add_rms_norm_tiling_arch35.cpp, RegbaseRFullLoad. Four
    # full-width ping-pong queues share one gamma and binary-fold scratch.
    item = ceil(_bytes_per_element(spec.input_dtype))
    width = align_up(spec.width * item, _UB_BLOCK_BYTES) // item
    lanes = _VECTOR_REGISTER_BYTES // _FP32_BYTES
    if not width or not spec.rows or width > (2 * lanes) ** 2:
        return EMPTY_SLOT
    fold = 1 << max(0, (width - 1).bit_length() - 1)
    scratch = align_up(ceil(fold / lanes) * _FP32_BYTES, _UB_BLOCK_BYTES)
    gamma = width * item
    row = 4 * _STREAM_SLOTS * gamma + width * _FP32_BYTES + scratch
    # The host reserves 1 KiB for RSTD alignment and queues two copies
    # of RSTD alongside one FP32 reduction buffer.
    capacity = (arch.ub_bytes - 1024 - gamma) // (row + (_STREAM_SLOTS + 1) * _FP32_BYTES)
    if capacity < 1:
        return EMPTY_SLOT
    owner_rows = ceil(spec.rows / arch.aiv_count)
    chunk = min(owner_rows, capacity)
    rstd = align_up(chunk * _FP32_BYTES, _UB_BLOCK_BYTES)
    return Slot.of(_UbTiles(ceil(owner_rows / chunk), gamma + chunk * row + (_STREAM_SLOTS + 1) * rstd, _ADD_RMS_QUEUE_PLANES))


def _add_rms_quant_passes(
    spec: VectorNormKernelSpec, work: _VectorWork, op: PhysicalKernelOp, hw: ResolvedHardwareEnv,
) -> _VectorWork:
    # The regbase performance template writes the FP32 residual sum, reads
    # it for square reduction and normalization, then reloads normalized
    # values for per-row scaling and output conversion.
    arch = hw.microarch.value
    dtype = canonical_format(spec.input_dtype)
    tile = _regbase_tile(spec, dtype, arch)
    if not tile.base_m:
        return work
    n = spec.rows * spec.width
    item = ceil(_bytes_per_element(dtype))
    ub_read = n * ((_RMS_QUANT_RELOADS + spec.has_bias + spec.has_smooth_scale) * item
                   + _RMS_QUANT_RELOADS * _FP32_BYTES)
    ub_write = n * (item + 2 * _FP32_BYTES + 1)
    ub = tile.param_ub_bytes + tile.base_m * tile.row_ub_bytes
    residual = tuple(port for port in op.output_ports if port.port_name in {"x", "residual"})
    residual_write = _port_bytes(residual) if op.output_ports else n * item
    lanes = _VECTOR_REGISTER_BYTES // _FP32_BYTES
    horizontal = min(work.reduction, 2 * spec.rows * (lanes + ceil(spec.width / lanes)))
    # The generic quant work already counts one output cast and one multiply.
    return replace(
        work, alu=work.alu - 2 * n + work.reduction - horizontal,
        reduction=horizontal,
        casts=n * (_INT8_CAST_PASSES + (_RMS_QUANT_X_CASTS + spec.has_bias + spec.has_smooth_scale)
                   * (item < _FP32_BYTES)),
        ub_read=ub_read, ub_write=ub_write, ub_bytes=ub, owner_dma=True, overlap_ub=True,
        barriers=tile.outer_loops, active_cores=tile.active_cores,
        residual_add=n if residual_write else 0,
        residual_casts=n * (_RMS_QUANT_X_CASTS - 1) if residual_write and item < _FP32_BYTES else 0,
        residual_write=residual_write,
        load_issues=1 + 2 * tile.outer_loops,
        store_issues=tile.outer_loops,
    )


def _gdn_gating_work(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _VectorWork:
    rows, heads = spec.rows, spec.width
    n = rows * heads
    dtype = _bytes_per_element(spec.input_dtype)
    ports = {port.port_name: port for port in op.input_ports}
    beta_port = next((port for port in op.output_ports
                      if port.port_name in {"output", "beta_output", "bf16_beta"}), None)
    beta_item = _bytes_per_element(beta_port.dtype if beta_port else spec.output_dtype)
    read = 2 * n * dtype + 2 * heads * _FP32_BYTES
    for name, default in (("a", n * dtype), ("b", n * dtype),
                          ("a_log", heads * _FP32_BYTES), ("dt_bias", heads * _FP32_BYTES)):
        if port := ports.get(name):
            read += _port_bytes((port,)) - default
    write: float = _port_bytes(op.output_ports)
    if not any(port.port_name in {"g", "fp32_decay"} for port in op.output_ports):
        write += n * _FP32_BYTES
    if beta_port is None:
        write += n * beta_item
    arch = hw.microarch.value
    cores = len(op.stream_overlap.value.aiv_core_partition) if op.stream_overlap.present else 0
    cores = cores or arch.aiv_count
    row_iter = ceil(ceil(rows / cores) / _GDN_BATCH_TILE)
    head_tiles = ceil(heads / _GDN_HEAD_TILE)
    ticks = row_iter * head_tiles
    lanes = _GDN_BATCH_TILE * _GDN_HEAD_TILE
    # The tile loops issue masked lanes. Count them in the service rate
    # while keeping useful operations and compulsory bytes in the floor.
    utilization = n / (cores * ticks * lanes)
    alpha = ports.get("a") or ports.get("alpha")
    beta = ports.get("b") or ports.get("beta")
    alu, special, casts = gdn_gate_work(
        n, alpha.dtype if alpha else spec.decay_input_dtype or spec.input_dtype,
        beta.dtype if beta else spec.beta_input_dtype or spec.input_dtype,
        beta_port.dtype if beta_port else spec.beta_output_dtype or spec.output_dtype,
    )
    # The parameter-plane masks only test the head bounds, so each launched
    # program reloads them even when its batch lanes are all masked.
    params = sum(
        _port_bytes((ports[name],)) if name in ports else heads * _FP32_BYTES
        for name in ("a_log", "dt_bias")
    )
    # The strided tile lowers to masked vector packs, including the branch
    # selection. The dependent packs wait for UB writeback before reissue.
    packs = ceil(lanes / (_VECTOR_REGISTER_BYTES // _FP32_BYTES))
    return _VectorWork(
        alu=alu, special=special, casts=casts, read=read, write=write,
        active_cores=cores, owner_dma=True, lane_utilization=utilization,
        ub_bytes=ceil(lanes * (2 * dtype + 2 * _FP32_BYTES) + 2 * _GDN_HEAD_TILE * _FP32_BYTES),
        load_issues=ticks * _GDN_LOAD_COUNT, store_issues=ticks * _GDN_STORE_COUNT,
        parameter_reload_bytes=(cores * row_iter - 1) * params,
        control_cycles=ticks * packs * _GDN_SOFTPLUS_DEPENDENCIES * _VECTOR_DEPENDENCY_CYCLES,
    )


def _split_qkv_rmsnorm_rope_work(
    spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv,
) -> _VectorWork:
    arch = hw.microarch.value
    ports = {port.port_name: port for port in op.output_ports}
    inputs = {port.port_name: port for port in op.input_ports}
    q = ports.get("query") or ports.get("out_q")
    k = ports.get("key") or ports.get("out_k")
    v = ports.get("value") or ports.get("out_v")
    gate = ports.get("gate") or ports.get("out_gate")
    qkv = inputs.get("in_qkv") or inputs.get("output")
    gamma = inputs.get("q_weight")
    coefficients = inputs.get("cos_sin")
    item = ceil(_bytes_per_element(spec.input_dtype))
    # The spec can carry a padded launch row count. Port shapes describe
    # the logical strides even when the launch has a masked token tail.
    rows = q.logical_shape[0] if q else spec.rows
    if not rows:
        return _VectorWork()
    rotary = spec.rotary.value if spec.rotary.present else None
    q_heads = rotary.num_heads if rotary else spec.num_heads
    declared_head = spec.head_dim or (rotary.head_dim if rotary else 0)
    qkv_width = prod(qkv.logical_shape[1:]) if qkv else 0
    gate_elements = prod(gate.logical_shape) if gate else 0
    q_width = prod(q.logical_shape[1:]) if q else (q_heads * declared_head or spec.width)
    kv = k or v
    k_width = (prod(kv.logical_shape[1:]) if kv else
               max(0, ((qkv_width or spec.width) - q_width - gate_elements // rows) // 2))
    # Older compiled ports flatten heads and omit gamma/rotary metadata.
    # Gated QKV uses the partial rotary layout, ordinary QKV the full layout.
    default_head = _ROPE_GATED_HEAD_DIM if gate else _ROPE_LEGACY_HEAD_DIM
    port_head = q.logical_shape[-1] if q and len(q.logical_shape) > 2 else 0
    head = (declared_head or port_head
            or (prod(gamma.logical_shape) if gamma else gcd(default_head, q_width, k_width)))
    rope_dim = (rotary.rotary_dim if rotary else coefficients.logical_shape[-1] if coefficients
                else head // _ROPE_GATED_ROTARY_DIVISOR if gate else head)
    heads = (q_width + k_width) // head
    coefficient_elements = rows * rope_dim
    weights = 2 * head * item * (1 + spec.has_bias)
    coef_bytes = 0 if coefficients else coefficient_elements * item
    auxiliary = coef_bytes + (0 if gamma else weights)
    read = _port_bytes(op.input_ports) + auxiliary
    if qkv is None and not op.input_ports:
        read += rows * (q_width + 2 * k_width) * item
    write = _port_bytes(op.output_ports)
    # The compiled graph can omit V when its cache path uses a QKV view.
    if "value" not in ports and "out_v" not in ports:
        write += rows * k_width * item
    if q is None:
        write += rows * q_width * item
    if k is None:
        write += rows * k_width * item
    cores = (len(op.stream_overlap.value.aiv_core_partition) if op.stream_overlap.present else 0)
    active = min(rows, cores or arch.aiv_count)
    token_rounds = ceil(rows / active)
    simt = arch.simt_supported
    # Each chain squares, folds the head, takes the reciprocal square root,
    # normalizes, scales and rotates. SIMT batches independent heads together.
    head_groups = ceil(heads * head / _TRITON_SIMT_THREADS) if simt else heads
    dependencies = _ROPE_NORM_ROTATE_DEPENDENCIES + ceil(head / (_VECTOR_REGISTER_BYTES // _FP32_BYTES)) - 1
    rounds = token_rounds * head_groups
    # The first vector tile pays the dependency latency. The steady-state
    # loop interleaves independent token chains and pays each instruction's issue.
    control_cycles = (rounds * dependencies * _VECTOR_DEPENDENCY_CYCLES if simt else
                      (rounds + head_groups * (_VECTOR_DEPENDENCY_CYCLES - 1)) * dependencies)
    alu, reduction, special, casts = split_qkv_rotary_work(
        rows, heads, head, rope_dim, gate_elements, bias=spec.has_bias, narrow=item < _FP32_BYTES,
    )
    return _VectorWork(
        alu=alu, reduction=reduction, special=special, casts=casts,
        read=read, write=write, active_cores=active, owner_dma=True,
        ub_bytes=min(arch.ub_bytes, (q_width + k_width) * _FP32_BYTES + weights + rope_dim * item),
        parameter_reload_bytes=(active - 1) * weights,
        load_issues=2 + token_rounds * (_ROPE_SIMT_TOKEN_LOADS if simt else _ROPE_VECTOR_TOKEN_LOADS),
        store_issues=token_rounds * (_ROPE_QKV_QUEUES + (gate is not None)),
        control_cycles=control_cycles,
        auxiliary_read=auxiliary,
    )


def _synthetic_port(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorPortContract:
    size = ceil(prod(shape) * _bytes_per_element(dtype))
    return TensorPortContract(name, "ND", dtype, shape, shape, size, size)


def _gather_ssa_inputs(
    spec: VectorNormKernelSpec, op: PhysicalKernelOp, out_port: TensorPortContract,
) -> tuple[TensorPortContract, tuple[TensorPortContract, ...]]:
    """Separate gathered payload slice bytes from index tensor ports without reading the full table."""
    src_port: TensorPortContract | None = None
    idx_ports: list[TensorPortContract] = []
    for port in op.input_ports:
        is_index = port.port_name in _INDEX_PORT_NAMES or (
            canonical_format(port.dtype) in _INTEGER_DTYPES and canonical_format(out_port.dtype) not in _INTEGER_DTYPES
        )
        if is_index:
            idx_ports.append(port)
        elif src_port is None:
            src_port = port
        else:
            idx_ports.append(port)
    gathered_bytes = ceil(prod(out_port.logical_shape) * _bytes_per_element(out_port.dtype))
    if src_port is not None:
        gathered_port = replace(
            src_port, dtype=out_port.dtype,
            logical_shape=out_port.logical_shape, physical_shape=out_port.logical_shape,
            payload_bytes=gathered_bytes, physical_bytes=gathered_bytes,
        )
    else:
        gathered_port = _synthetic_port("src", out_port.logical_shape, out_port.dtype)
    if not idx_ports:
        idx_count = (
            prod(out_port.logical_shape) if spec.variant == "gather_d"
            else (spec.rows if spec.rows > 0 else out_port.logical_shape[0])
        )
        idx_dtype = DTypeCode.INT32 if spec.gather_index_dtype_bytes == _FP32_BYTES else DTypeCode.INT64
        idx_ports.append(_synthetic_port("indices", (max(1, idx_count),), idx_dtype))
    return gathered_port, tuple(idx_ports)


def _execution_port(op: PhysicalKernelOp, spec: VectorNormKernelSpec, port: TensorPortContract) -> TensorPortContract:
    # The pointwise kernel traverses the graph's complete launch domain.
    # Keep the unpadded SSA shape and storage on the enclosing physical op.
    cap = op.logical_attrs.abi
    if (spec.variant in {"pointwise_activation", "pointwise_alu"} and cap.present
            and cap.value.graph_captured.value_or(False) and port.logical_shape
            and port.logical_shape[0] == cap.value.graph_active_query_rows.value_or(0) < spec.rows
            and cap.value.graph_physical_query_rows.value_or(0) == spec.rows
            and port.physical_shape == (spec.rows, *port.logical_shape[1:])):
        return replace(port, logical_shape=port.physical_shape, payload_bytes=port.physical_bytes)
    return port


def _small_op_ssa(spec: VectorNormKernelSpec, op: PhysicalKernelOp) -> VectorSemantics | None:
    """Synthesize explicit VectorSemantics SSA for small aclnn pointwise, fill, cast, copy, and gather ops."""
    if (spec.kv_pointwise_kind.present or spec.pad_geometry.present or spec.dcp_lse_merge.present
            or spec.compression_pool.present or spec.candidate_merge.present or spec.gelu.present
            or spec.kda_gate_width or spec.deepselect_topk.present or spec.rotary.present
            or spec.variant in _SSA_EXCLUDED_VARIANTS or len(op.output_ports) > 1):
        return None
    abi = op.abi_binding
    symbol = abi.aclnn_symbol
    impl = abi.implementation_id
    if symbol == "precompute_rope_cos_sin_kernel":
        return None
    if op.output_ports:
        out_port = _execution_port(op, spec, op.output_ports[0])
        shape = out_port.logical_shape
    elif spec.rows > 0 and spec.width > 0:
        shape = (spec.rows, spec.width)
        out_port = _synthetic_port("output", shape, spec.output_dtype)
    else:
        return None
    if not shape or 0 in shape:
        return None

    target_elements = prod(shape)

    def input_port(index: int, default_dtype: DTypeCode = spec.input_dtype) -> TensorPortContract:
        if index < len(op.input_ports):
            port = _execution_port(op, spec, op.input_ports[index])
            if port.logical_shape and prod(port.logical_shape) > target_elements:
                slice_bytes = ceil(target_elements * _bytes_per_element(port.dtype))
                return replace(
                    port, logical_shape=shape, physical_shape=shape,
                    payload_bytes=slice_bytes, physical_bytes=slice_bytes,
                )
            return port
        return _synthetic_port(f"x{index}", shape, default_dtype)

    key = symbol if (
        symbol in _SMALL_BINARY_SSA_OPS or symbol in _SMALL_SCALAR_SSA_OPS or symbol in _SMALL_UNARY_SSA_OPS
        or symbol in _SMALL_FILL_OPS or symbol in _INDEXED_GATHER_OPS
        or symbol in {cann_symbols.Silu, cann_symbols.Clamp, cann_symbols.Cast, cann_symbols.InplaceCopy,
                      cann_symbols.InplaceMaskedFillScalar, cann_symbols.SWhere, cann_symbols.Slice,
                      cann_symbols.ViewCopy, "_flash_attention_gate_kernel"}
    ) else impl

    if symbol == "muls_add_kernel":
        first, second = input_port(0), input_port(1)
        muls_add_terms = (
            VectorTermBinding("scaled", "binary", "mul", ("in_0", 1), shape, first.dtype),
            VectorTermBinding("y", "binary", "add", ("scaled", "in_1"), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), second)), muls_add_terms, ((PortName("y"), out_port),))
    if key in _SMALL_BINARY_SSA_OPS:
        kind, operation = _SMALL_BINARY_SSA_OPS[key]
        first, second = input_port(0), input_port(1)
        term = VectorTermBinding("y", kind, operation, ("in_0", "in_1"), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), second)), (term,), ((PortName("y"), out_port),))
    if key in _SMALL_SCALAR_SSA_OPS:
        kind, operation = _SMALL_SCALAR_SSA_OPS[key]
        first = input_port(0)
        term = VectorTermBinding("y", kind, operation, ("in_0", 1), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if (key == cann_symbols.Sigmoid
            and op.semantics.present and isinstance(sem := op.semantics.value, NormPointwiseSemantics)
            and sem.activation.kind == "clipped_swiglu"):
        first = input_port(0)
        alpha = sem.activation.alpha
        gate_terms: tuple[VectorTermBinding, ...] = (
            (
                VectorTermBinding("scaled", "binary", "mul", ("in_0", alpha), shape, first.dtype),
                VectorTermBinding("s", "unary", "sigmoid", ("scaled",), shape, first.dtype),
                VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
            if alpha != 1.0
            else (
                VectorTermBinding("s", "unary", "sigmoid", ("in_0",), shape, first.dtype),
                VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
        )
        return VectorSemantics(((PortName("in_0"), first),), gate_terms, ((PortName("y"), out_port),))
    if key in _SMALL_UNARY_SSA_OPS:
        kind, operation = _SMALL_UNARY_SSA_OPS[key]
        first = input_port(0)
        term = VectorTermBinding("y", kind, operation, ("in_0",), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.Silu:
        first = input_port(0)
        terms = (
            VectorTermBinding("s", "unary", "sigmoid", ("in_0",), shape, first.dtype),
            VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first),), terms, ((PortName("y"), out_port),))
    if key == cann_symbols.Clamp:
        first = input_port(0)
        terms = (
            VectorTermBinding("lo", "binary", "max", ("in_0", 0), shape, first.dtype),
            VectorTermBinding("y", "binary", "min", ("lo", 1), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first),), terms, ((PortName("y"), out_port),))
    if key == "_flash_attention_gate_kernel":
        attn, gate = input_port(0), input_port(1)
        gate_shape = gate.logical_shape if gate.logical_shape and 0 not in gate.logical_shape else shape
        terms = (
            VectorTermBinding("g", "unary", "sigmoid", ("in_1",), gate_shape, gate.dtype),
            VectorTermBinding("y", "binary", "mul", ("in_0", "g"), shape, attn.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), attn), (PortName("in_1"), gate)), terms, ((PortName("y"), out_port),))
    if key == cann_symbols.SWhere:
        cond, first, second = input_port(0, DTypeCode.BOOL), input_port(1), input_port(2)
        term = VectorTermBinding("y", "select", "where", ("in_0", "in_1", "in_2"), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(
            ((PortName("in_0"), cond), (PortName("in_1"), first), (PortName("in_2"), second)),
            (term,), ((PortName("y"), out_port),),
        )
    if key in _SMALL_FILL_OPS:
        term = VectorTermBinding("y", "fill", "constant", (0,), shape, out_port.dtype)
        return VectorSemantics((), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.InplaceMaskedFillScalar:
        if len(op.input_ports) >= 2:
            first, mask = input_port(0), input_port(1, DTypeCode.BOOL)
            term = VectorTermBinding("y", "select", "where", ("in_1", "in_0", 0), shape, first.dtype,
                                     result_dtype=Slot.of(out_port.dtype))
            return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), mask)),
                                   (term,), ((PortName("y"), out_port),))
        mask = input_port(0, DTypeCode.BOOL)
        term = VectorTermBinding("y", "fill", "constant", (0,), shape, out_port.dtype)
        return VectorSemantics(((PortName("in_0"), mask),), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.Cast or spec.variant == "cast":
        first = input_port(0)
        term = vector_cast("y", "in_0", shape, first.dtype, out_port.dtype)
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if key in {cann_symbols.InplaceCopy, cann_symbols.Slice, cann_symbols.ViewCopy}:
        copy_src: TensorPortContract | None = None
        if key == cann_symbols.InplaceCopy and len(op.input_ports) == 2:
            copy_src = input_port(1)
        elif len(op.input_ports) <= 1:
            copy_src = input_port(0)
        if copy_src is not None:
            required_bytes = ceil(target_elements * _bytes_per_element(copy_src.dtype))
            if (copy_src.dtype == out_port.dtype and copy_src.physical_bytes >= required_bytes
                    and out_port.physical_bytes >= required_bytes):
                move_op: Literal["copy", "slice"] = "slice" if key == cann_symbols.Slice else "copy"
                term = VectorTermBinding("y", "indexed_move", move_op, ("in_0",), shape, copy_src.dtype,
                                         result_shape=Slot.of(shape), result_dtype=Slot.of(out_port.dtype))
                return VectorSemantics(((PortName("in_0"), copy_src),), (term,), ((PortName("y"), out_port),))
    if key in _INDEXED_GATHER_OPS or spec.variant in {"gather_d", "indexed_gather"}:
        gathered, indices = _gather_ssa_inputs(spec, op, out_port)
        inputs = ((PortName("in_0"), gathered), *(
            (PortName(f"idx_{i}"), port) for i, port in enumerate(indices)
        ))
        if indices:
            idx_shape = indices[0].logical_shape if indices[0].logical_shape and 0 not in indices[0].logical_shape else (spec.rows,)
            terms = (
                VectorTermBinding("addr", "binary", "mul", ("idx_0", 1), idx_shape, indices[0].dtype),
                VectorTermBinding("y", "indexed_move", "gather", ("in_0", "addr"), shape, gathered.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
            return VectorSemantics(inputs, terms, ((PortName("y"), out_port),))
        if gathered.dtype == out_port.dtype:
            term = VectorTermBinding("y", "indexed_move", "copy", ("in_0",), shape, gathered.dtype,
                                     result_shape=Slot.of(shape), result_dtype=Slot.of(out_port.dtype))
            return VectorSemantics(inputs, (term,), ((PortName("y"), out_port),))
    return None


def _auxiliary_vector_work(spec: VectorNormKernelSpec, op: PhysicalKernelOp) -> _VectorWork:
    n = spec.rows * spec.width
    in_item = _bytes_per_element(spec.input_dtype)
    out_item = _bytes_per_element(spec.output_dtype)
    read = n * in_item
    write = n * out_item
    impl = op.abi_binding.implementation_id
    symbol = op.abi_binding.aclnn_symbol
    if spec.variant == "attention_metadata" or impl == "gbsa_metadata":
        return _VectorWork(read=_port_bytes(op.input_ports), write=_port_bytes(op.output_ports))
    if spec.kv_pointwise_kind.present:
        kind = spec.kv_pointwise_kind.value
        # The producer binds the coefficient once, even when it broadcasts over
        # several tokens. Clamp bounds are scalar attributes.
        alu_per_element = {
            "mul_inverse_scale": 1, "add_offset": 1, "round": _KV_ROUND_SIGN_OPS,
            "clamp": _KV_CLAMP_OPS, "cast_int8": 0,
        }[kind]
        kv_read: float = (
            _port_bytes(op.input_ports) if op.input_ports
            else read + (spec.width * in_item if kind in _KV_AFFINE_ARITHMETIC else 0)
        )
        return _VectorWork(
            alu=n * alu_per_element, casts=n if kind in {"round", "cast_int8"} else 0,
            read=kv_read, write=write,
        )
    if (impl in {"swiglustep", "_swiglustep_kernel"} and op.semantics.present
            and isinstance(semantics := op.semantics.value, NormPointwiseSemantics) and spec.variant in _GATED):
        passes = clipped_swiglu_passes(semantics.activation.alpha, semantics.activation.beta)
        return _VectorWork(alu=(passes - 1) * n, special=n, read=2 * read, write=write)
    if spec.variant in _GATED:
        return _VectorWork(alu=_SILU_GATE_ALU_OPS_PER_ELEMENT * n, special=n, read=2 * read, write=write)
    if spec.pad_geometry.present:
        input_rows, output_rows = spec.pad_geometry.value
        return _VectorWork(
            alu=sequence_right_pad_work(input_rows, output_rows, spec.width),
            read=input_rows * spec.width * in_item,
            write=output_rows * spec.width * out_item,
        )
    if spec.dcp_lse_merge.present:
        merge = spec.dcp_lse_merge.value
        if op.input_ports:
            merge_read: float = _port_bytes(op.input_ports)
        else:
            d_tiles = 1
            if merge.fast and spec.width > 0:
                pow2_d = 1 << (spec.width - 1).bit_length()
                block_d = min(pow2_d, _DCP_FAST_MERGE_MAX_BLOCK_D)
                d_tiles = max(1, ceil(spec.width / block_d))
            merge_read = (
                spec.rows * merge.partitions * (spec.width * in_item + d_tiles * _FP32_BYTES)
                + merge.heads * merge.current_rows * (spec.width * in_item + _FP32_BYTES)
            )
        return _VectorWork(
            reduction=merge.arithmetic(spec.rows, spec.width),
            read=merge_read, write=_port_bytes(op.output_ports) if op.output_ports else write,
        )
    if spec.candidate_merge.present:
        merge_read, merge_write, merge_ops = spec.candidate_merge.value.work()
        return _VectorWork(sort=ceil(merge_ops), read=merge_read, write=merge_write)
    if spec.variant == "topk_sort":
        if spec.reduction_extent:
            shape = next((port.logical_shape for port in op.output_ports if port.logical_shape), ())
            sort_rows = prod(shape[:-1]) if shape else spec.rows
            sort = sort32_topk_work(sort_rows, spec.reduction_extent)
            topk_read: float = (
                _port_bytes(op.input_ports) if op.input_ports
                else sort_rows * spec.reduction_extent * in_item
            )
        elif symbol == cann_symbols.TopkV2 and op.input_ports:
            sort = router_topk_work(spec.rows, op.input_ports[0].logical_shape[-1], spec.width, "expert_topk")
            topk_read = _port_bytes(op.input_ports)
        else:
            sort_width = (
                op.input_ports[0].logical_shape[-1]
                if op.input_ports and op.input_ports[0].logical_shape else spec.width
            )
            sort = sort32_topk_work(spec.rows, sort_width) if sort_width > 1 else n
            topk_read = _port_bytes(op.input_ports) if op.input_ports else read
        return _VectorWork(
            sort=sort, read=topk_read,
            write=_port_bytes(op.output_ports) if op.output_ports else write,
        )
    if spec.variant in {"gather_d", "indexed_gather"} and spec.gather_src_width:
        indices = n if spec.variant == "gather_d" else spec.rows
        return _VectorWork(read=read + indices * spec.gather_index_dtype_bytes, write=write)
    if spec.variant in {"cast", "dequantize", "quantize"}:
        return _VectorWork(alu=0 if spec.variant == "quantize" else n, read=read, write=write)
    port_read: float = _port_bytes(op.input_ports) if op.input_ports else read
    port_write: float = _port_bytes(op.output_ports) if op.output_ports else write
    if spec.variant == "qk_rmsnorm_rotary":
        norm_elements = sum(prod(port.logical_shape) for port in op.output_ports) or n
        stat_elements = prod(op.input_ports[2].logical_shape) if len(op.input_ports) > 2 else spec.rows
        alu = (_QK_ROPE_ROTARY_OPS * n + _QK_ROPE_WEIGHT_SCALE_OPS * norm_elements
               + _QK_ROPE_INV_RMS_OPS * stat_elements)
        return _VectorWork(alu=alu, read=port_read, write=port_write)
    if impl == TRITON_QK_NORM_ROPE_CACHE_ABI:
        rms_alu, rms_red, rms_sfu = rms_work(spec.rows, spec.width, weighted=spec.has_norm_weight,
                                             weight_offset=spec.has_norm_weight_offset)
        return _VectorWork(alu=rms_alu + _ROPE_ROTATE_ALU_OPS * n, reduction=rms_red, special=rms_sfu,
                           read=port_read, write=port_write)
    if symbol == "_split_qkv_and_compute_local_qk_var_kernel":
        qk_elements = sum(prod(port.logical_shape) for port in op.output_ports if port.port_name in {"query", "key"})
        return _VectorWork(alu=2 * qk_elements + n, read=port_read, write=port_write)
    if impl in {"l2norm_fwd_kernel2_loop", cann_symbols.L2Normalize}:
        return _VectorWork(alu=_L2NORM_ALU_OPS * n, reduction=max(0, n - spec.rows), special=spec.rows,
                           read=port_read, write=port_write)
    if impl == cann_symbols.GeGlu:
        geglu_alu, geglu_sfu = gelu_work(n, "gelu_tanh")
        return _VectorWork(alu=geglu_alu + n, special=geglu_sfu,
                           read=_port_bytes(op.input_ports) if op.input_ports else 2 * read, write=port_write)
    if symbol == cann_symbols.Softmax:
        return _VectorWork(alu=_SOFTMAX_ALU_OPS * n, reduction=_SOFTMAX_REDUCE_PASSES * max(0, n - spec.rows),
                           special=n, read=port_read, write=port_write)
    if impl == cann_symbols.ArgMax:
        in_elements = prod(op.input_ports[0].logical_shape) if op.input_ports and op.input_ports[0].logical_shape else n
        return _VectorWork(reduction=max(0, in_elements - n), read=port_read, write=port_write)
    if impl in _INDEXED_SCATTER_OPS:
        scatter_read = _port_bytes(op.input_ports[1:]) if len(op.input_ports) > 2 else port_read
        return _VectorWork(alu=max(1, spec.rows), read=scatter_read, write=port_write)
    if (impl in _PURE_MOVE_IMPLEMENTATIONS or symbol in _PURE_MOVE_IMPLEMENTATIONS
            or op.family in {"engram_rh2d", "tensor_copy"}):
        return _VectorWork(read=port_read, write=port_write)
    return _VectorWork(alu=n, read=port_read, write=port_write)


def _index_scan_work(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _VectorWork:
    implementation = op.abi_binding.implementation_id
    nonzero = implementation == cann_symbols.NonzeroV2
    if len(op.outputs) != 1 or len(op.inputs) not in ((1,) if nonzero else (2, 3)):
        raise ValueError(f"vector_index_scan_ports_required:{implementation}")
    output = op.outputs[0]
    if output.dtype not in {"int32", "int64"}:
        raise ValueError(f"vector_index_scan_requires_integer_output:{implementation}")
    source = op.inputs[0] if nonzero else op.inputs[1]
    if not source.logical_shape or min(source.logical_shape) < 0:
        raise ValueError(f"vector_index_scan_invalid_source_shape:{implementation}")
    elements = prod(source.logical_shape)
    arch = hw.microarch.value
    if nonzero:
        shape = output.logical_shape
        if len(shape) != 2 or shape[1] != len(source.logical_shape) or not 0 <= shape[0] <= elements:
            raise ValueError("vector_nonzero_invalid_coordinate_shape")
        # Compare, scan the mask, then turn each surviving offset into its coordinates.
        coordinates = prod(shape)
        ub_per_element = ceil(dtype_bytes(source.dtype)) + _FP32_BYTES + 1
        return _VectorWork(
            alu=elements + coordinates, reduction=max(0, elements - 1),
            read=source.physical_bytes, write=output.physical_bytes,
            active_cores=ceil(elements * ub_per_element / arch.l2_sector_bytes),
            ub_bytes=min(arch.ub_bytes, elements * ub_per_element), owner_dma=True,
        )

    sequence = op.inputs[0]
    shape = sequence.logical_shape
    if (not shape or min(shape) < 0 or output.logical_shape != source.logical_shape
            or (len(shape) > 1 and shape[:-1] != source.logical_shape[:-1])):
        raise ValueError("vector_search_sorted_invalid_shape")
    sorter = op.inputs[2:]
    if sorter and (sorter[0].logical_shape != shape or sorter[0].dtype not in {"int32", "int64"}):
        raise ValueError("vector_search_sorted_invalid_sorter")
    # Each binary search step reads a pivot, compares and updates its bounds.
    # A sorter introduces an additional indirect lookup for each pivot.
    probes = elements * shape[-1].bit_length()
    probe_bytes = dtype_bytes(sequence.dtype) + sum(dtype_bytes(layout.dtype) for layout in sorter)
    return _VectorWork(
        alu=_SEARCH_SORTED_ALU_OPS_PER_PROBE * probes + elements, read=source.physical_bytes + probes * probe_bytes,
        write=output.physical_bytes, active_cores=elements,
        ub_bytes=min(arch.ub_bytes, elements * (2 * _FP32_BYTES + ceil(probe_bytes))), owner_dma=True,
    )


def _vector_work(spec: VectorNormKernelSpec, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> _VectorWork:
    """[Cohesive-Pipeline] Derive vector ALU/SFU/reduction/DMA work from typed specs and port contracts."""
    if spec.deepselect_topk.present or op.abi_binding.implementation_id.startswith("deepselect_topk"):
        return _deepselect(spec, hw)
    rows, width = spec.rows, spec.width
    if rows < 0 or width < 0:
        raise ValueError("vector_negative_shape")
    if spec.variant == "attention_metadata" or op.abi_binding.implementation_id == "gbsa_metadata":
        return _auxiliary_vector_work(spec, op)
    if spec.variant == "reduce_sum":
        reduce_read: float = (
            _port_bytes(op.input_ports) if op.input_ports
            else rows * width * max(1, spec.reduction_extent) * _bytes_per_element(spec.input_dtype)
        )
        reduce_write: float = (
            _port_bytes(op.output_ports) if op.output_ports
            else rows * width * _bytes_per_element(spec.output_dtype)
        )
        return _VectorWork(
            reduction=reduction_sum_work(rows * width, spec.reduction_extent),
            read=reduce_read, write=reduce_write,
        )
    implementation = op.abi_binding.implementation_id
    if implementation in {cann_symbols.NonzeroV2, cann_symbols.SearchSorted}:
        return _index_scan_work(op, hw)
    if spec.compression_pool.present:
        pool = spec.compression_pool.value
        out_item = _bytes_per_element(spec.output_dtype)
        if pool.index_pool:
            pool_read: float = (
                pool.completed_rows * pool.ratio * pool.width * _POOL_ROW_PAIR_STREAMS * _FP32_BYTES
                + (pool.ratio * pool.width * _FP32_BYTES if pool.completed_rows else 0)
            )
            pool_write: float = (
                _port_bytes(op.output_ports) if op.output_ports
                else pool.completed_rows * pool.width * out_item
            )
        elif pool.projection_passes.present:
            pool_read = (
                (_POOL_ROW_PAIR_STREAMS * pool.completed_rows + pool.ratio)
                * pool.expansion * pool.width * _FP32_BYTES
            )
            pool_write = (
                _port_bytes(op.output_ports) if op.output_ports
                else pool.completed_rows * pool.width * out_item
            )
        else:
            pool_read = (
                pool.completed_rows * pool.ratio * _POOL_ROW_PAIR_STREAMS
                * pool.expansion * pool.width * _FP32_BYTES
            )
            pool_write = (
                _port_bytes(op.output_ports) if op.output_ports
                else (pool.valid_rows + pool.completed_rows) * pool.width * out_item
            )
        return _VectorWork(
            alu=pool.arithmetic(), active_cores=pool.completed_rows or pool.valid_rows,
            read=pool_read, write=pool_write,
        )
    if not rows or not width:
        return _VectorWork()
    n = rows * width
    item = _bytes_per_element(spec.input_dtype)
    if spec.gelu.present or implementation in _GELU or op.abi_binding.aclnn_symbol in _GELU:
        out_item = _bytes_per_element(spec.output_dtype)
        gate_read: float = _port_bytes(op.input_ports) if op.input_ports else n * item
        gate_write: float = _port_bytes(op.output_ports) if op.output_ports else n * out_item
        active_gelu = max(1, ceil(n * min(item, out_item) / _CACHE_LINE_BYTES))
        gelu_casts = ((item < _FP32_BYTES) + (out_item < _FP32_BYTES)) * n
        return _VectorWork(
            alu=_GELU_ALU_OPS * n, special=_GELU_SFU_OPS * n, casts=gelu_casts,
            read=gate_read, write=gate_write, active_cores=active_gelu, owner_dma=True,
        )
    if spec.kda_gate_width:
        gate_alu, special = kda_gate_work(rows, width, spec.kda_gate_width)
        gate_read = (
            rows * width * spec.kda_gate_width * item
            + (rows * width + width + width * spec.kda_gate_width) * _FP32_BYTES
        )
        gate_write = (
            _port_bytes(op.output_ports) if op.output_ports
            else rows * width * spec.kda_gate_width * _bytes_per_element(spec.output_dtype)
        )
        return _VectorWork(alu=gate_alu, special=special, read=gate_read, write=gate_write)
    if implementation == _SOFTPLUS:
        # Beta scale, threshold compare, add, divide/scale and select.
        out_item = _bytes_per_element(spec.output_dtype)
        active = ceil(n * min(item, out_item) / hw.microarch.value.l2_sector_bytes)
        return _VectorWork(alu=_SOFTPLUS_ALU_OPS * n, special=_SOFTPLUS_SFU_OPS * n,
                           active_cores=active, read=n * item, write=n * out_item)
    if implementation == _GDN_GATING or spec.variant == "gdn_gating":
        return _gdn_gating_work(spec, op, hw)
    if implementation == _SPLIT_QKV_ROPE:
        return _split_qkv_rmsnorm_rope_work(spec, op, hw)
    if implementation in _DYNAMIC_QUANT or implementation in _ADD_RMS_DYNAMIC_QUANT:
        spec = replace(spec, variant="add_rmsnorm_quant" if implementation in _ADD_RMS_DYNAMIC_QUANT else "quantize")
        if spec.quant_scale_plane == "none" and not spec.quant_group_size:
            spec = replace(spec, quant_scale_plane="per_token_fp32")
    if spec.variant in _NORM or implementation in _ADD_RMS | _ADD_RMS_BIAS or implementation == _GATED_LAYER_NORM:
        work = _norm_work(spec, op, implementation)
    else:
        work = _auxiliary_vector_work(spec, op)
    fp8 = canonical_format(spec.output_dtype) in _FP8
    tile_swiglu = implementation == _TILE_SWIGLU or (
        # Older portless requests express grouped FP8 using the nearest
        # quantization symbol. Its native CANN outputs are INT8 and INT4.
        implementation == _SWIGLU_QUANT and fp8 and hw.soc_arch == "A5" and not op.output_ports
    )
    tile_rms = implementation == _TILE_RMS or (
        implementation == _RMS_NORM and fp8 and hw.soc_arch == "A5" and not op.output_ports
    )
    native_swiglu = (implementation == _SWIGLU_QUANT and canonical_format(spec.output_dtype) == "int8"
                     and spec.quant_scale_plane in {"none", "per_token_fp32"} and spec.quant_group_size in {0, width})
    if native_swiglu:
        work = _swiglu_quant_work(spec, hw)
    elif tile_swiglu or tile_rms:
        work = _tile_quant_work(spec, work, hw, swiglu=tile_swiglu)
    alu: float = work.alu
    reduction = work.reduction
    read: float = work.read
    write: float = work.write
    if (not (native_swiglu or tile_swiglu or tile_rms)
            and (spec.variant in _QUANT or implementation == "_quantize_indexer_query_kernel")):
        q_alu, q_reduce, q_read, scale_write = _quant_work(spec)
        alu += q_alu + n * spec.has_smooth_scale
        reduction += q_reduce
        read += q_read + width * item * spec.has_smooth_scale
        write += scale_write
    if implementation in _DYNAMIC_QUANT and reduction and not spec.active_rows.present:
        # ReduceMax folds full-width vectors with lane-wise Max before
        # the final horizontal reduction. Only the latter uses P09.
        groups = n - reduction
        lanes = _VECTOR_REGISTER_BYTES // _FP32_BYTES
        horizontal = min(reduction, groups * (lanes - 1))
        alu += reduction - horizontal - n
        reduction = horizontal
        int8 = canonical_format(spec.output_dtype) == "int8"
        casts = (_INT8_CAST_PASSES if int8 and hw.soc_arch != "A5" else 1) + (item < _FP32_BYTES)
        work = replace(work, casts=casts * n)
    residual_ports: tuple[TensorPortContract, ...] = ()
    if spec.has_residual_add or spec.variant in _RESIDUAL_NORMS or implementation in _ADD_RMS | _ADD_RMS_BIAS:
        # A persistent FP32 residual may be bound separately from the activation.
        residual_ports = tuple(port for port in op.input_ports if port.port_name in {"residual", "x2"})
        if residual_ports:
            read += _port_bytes(residual_ports) - n * item
    read -= sum(port.physical_bytes + port.scale_bytes for port in op.input_ports
                if port.onchip_ub_resident and port not in residual_ports)
    if op.output_ports:
        write = _port_bytes(op.output_ports)
    active_cores = rows
    if (hw.soc_arch in {"A2", "A3"} and implementation in _DYNAMIC_QUANT
            and implementation != cann_symbols.DynamicQuantV2
            and not spec.active_rows.present
            and not any(port.port_name == "group_index" for port in op.input_ports)
            and not any(port.port_name == "offset" for port in op.output_ports)
            and canonical_format(spec.output_dtype) in {"int8", "int4"}
            and spec.quant_group_size in {0, spec.width}):
        active_cores = _dynamic_quant_a3_cores(spec, op, hw.microarch.value)
        work = replace(work, owner_dma=True)
    if implementation in _SWIGLU:
        # swi_glu_tiling.cpp aligns column partitions to the 512 B cache line.
        columns = ceil(width * item / _CACHE_LINE_BYTES)
        active_cores = rows * columns
        aiv_limit = (
            len(op.stream_overlap.value.aiv_core_partition)
            if op.stream_overlap.present and op.stream_overlap.value.aiv_core_partition
            else hw.microarch.value.aiv_count
        )
        swiglu_tiles = _stream_tiles(spec, implementation, min(active_cores, aiv_limit), hw.microarch.value.ub_bytes)
        alu = _GATE_ALU_PASSES * n
        if implementation == cann_symbols.ClippedSwiglu:
            if op.semantics.present and isinstance(semantics := op.semantics.value, NormPointwiseSemantics):
                passes = clipped_swiglu_passes(semantics.activation.alpha, semantics.activation.beta)
                alu = max(_CLIPPED_SWIGLU_ALU_PASSES, passes - _CLIPPED_SWIGLU_SFU_PASSES) * n
            else:
                alu = _CLIPPED_SWIGLU_ALU_PASSES * n
        if spec.variant not in _GATED:
            read = _port_bytes(op.input_ports) if op.input_ports else 2 * n * item
        work = replace(
            work, alu=alu, special=2 * n,
            casts=_SWIGLU_NARROW_CASTS * n * (item < _FP32_BYTES),
            barriers=_SWIGLU_BARRIERS_PER_TILE * swiglu_tiles.count,
            owner_dma=True,
        )
        alu = work.alu
    elif _flat_stream(spec, implementation) and hw.microarch.present:
        # A contiguous partition must cover a sector on the narrower plane
        # before another core can take ownership without splitting a sector.
        narrow_item = min(item, _bytes_per_element(spec.output_dtype))
        active_cores = ceil(n * narrow_item / hw.microarch.value.l2_sector_bytes)
    work = replace(work, alu=alu, reduction=reduction, read=read, write=write, active_cores=active_cores)
    native_add_quant = (
        implementation in _ADD_RMS_DYNAMIC_QUANT and hw.soc_arch == "A5"
        and canonical_format(spec.output_dtype) == "int8" and spec.quant_scale_plane == "per_token_fp32"
        and canonical_format(spec.input_dtype) in {"bf16", "fp16", "fp32"}
        and spec.quant_group_size in {0, spec.width}
        and not any(port.port_name in {"y2", "scale2"} for port in op.output_ports)
    )
    if implementation in _ADD_RMS_DYNAMIC_QUANT and canonical_format(spec.output_dtype) == "int8":
        # A3 helper::Div and the Arch35 register implementation both
        # divide the normalized values by the row scale before casting.
        work = replace(work, special=work.special + n)
        if native_add_quant:
            return _add_rms_quant_passes(spec, work, op, hw)
        # The vector API widens residual inputs and gamma and narrows the
        # quantized result through its integer and half-precision scratch.
        casts = _INT8_CAST_PASSES + (_RMS_QUANT_X_CASTS + spec.has_bias + spec.has_smooth_scale) * (item < _FP32_BYTES)
        return replace(work, alu=work.alu - n, casts=casts * n)
    if implementation in _ADD_RMS or (hw.soc_arch == "A5" and op.abi_binding.aclnn_symbol in _ADD_RMS):
        # AddRmsNorm writes residual, rstd and y and reads gamma once per
        # owner. Its first input DMA batch includes both residual operands.
        owners = min(rows, hw.microarch.value.aiv_count)
        if op.stream_overlap.present and op.stream_overlap.value.aiv_core_partition:
            owners = min(owners, len(op.stream_overlap.value.aiv_core_partition))
        if not op.output_ports:
            work = replace(work, write=work.write + rows * _FP32_BYTES)
        native = _add_rms_tiles(spec, hw.microarch.value) if hw.soc_arch == "A5" else EMPTY_SLOT
        if native.present:
            owners = min(owners, ceil(rows / ceil(rows / hw.microarch.value.aiv_count)))
            work = replace(work, active_cores=owners, native_tiles=native, lane_utilization=rows / (owners * ceil(rows / owners)))
            # Register kernels fold vectors before the final horizontal
            # reduction. The binary-fold additions use the ALU pipe.
            lanes = _VECTOR_REGISTER_BYTES // _FP32_BYTES
            horizontal = min(work.reduction, rows * (lanes + ceil(width / lanes)))
            work = replace(work, alu=work.alu + work.reduction - horizontal, reduction=horizontal)
        return replace(
            work, owner_dma=True,
            parameter_reload_bytes=ceil((owners - 1) * width * item),
            load_issues=1 + 2,
            store_issues=1 + 2,
        )
    return work


def _stream_tiles(spec: VectorNormKernelSpec, implementation: str, active: int, ub: int) -> _UbTiles:
    item = ceil(_bytes_per_element(spec.input_dtype))
    output = ceil(_bytes_per_element(spec.output_dtype))
    if implementation in _SWIGLU:
        # AscendC queues gate, up and output, with FP32 scratch for SiLU.
        slots = _SWIGLU_QUEUE_PLANES * item + _SWIGLU_FP32_TEMP_PLANES * _FP32_BYTES
        align = max(1, _CACHE_LINE_BYTES // item)
        columns = align_up(spec.width, align)
        # Fit a fixed column partition in UB. A larger batch only adds
        # tiles, so the final wave cannot repartition earlier rows.
        max_columns = ub // (_STREAM_SLOTS * slots) // align * align
        if not max_columns:
            return _UbTiles(1, 0, _SWIGLU_QUEUE_PLANES)
        row_tiles = ceil(columns / max_columns)
        tile_columns = align_up(ceil(columns / row_tiles), align)
        tile_rows = max(1, min(ub // (_STREAM_SLOTS * slots * tile_columns), ceil(spec.rows / active)))
        tiles = ceil(spec.rows / tile_rows) * row_tiles
        waves = ceil(tiles / active)
        return _UbTiles(waves, _STREAM_SLOTS * tile_rows * tile_columns * slots,
                        _SWIGLU_QUEUE_PLANES, min(1.0, active / tiles))

    residual = implementation in _ADD_RMS_DYNAMIC_QUANT
    quant = implementation in _DYNAMIC_QUANT or residual
    queues = 2 + quant
    # Two input/output queue slots with a full FP32 working row for each
    # tile, plus the fused residual/normalization intermediate when needed.
    columns = align_up(spec.width * item, _UB_BLOCK_BYTES) // item
    row_bytes = columns * (item * (1 + 2 * residual) + output + _FP32_BYTES * (1 + residual))
    row_bytes += _UB_BLOCK_BYTES if quant else 0
    tile_rows = min(ceil(spec.rows / active), ub // (_STREAM_SLOTS * row_bytes))
    if not tile_rows:
        return _UbTiles(1, 0, queues)
    return _UbTiles(ceil(spec.rows / (active * tile_rows)), _STREAM_SLOTS * tile_rows * row_bytes, queues)


def _split_access(access: DirectionalHbmAccess, count: int, fraction: float, *, tail: bool) -> DirectionalHbmAccess:
    repeats, sector = count - 1, access.sector_bytes
    hit = floor(access.hit_bytes * fraction / sector) * sector
    miss = floor(access.miss_bytes * fraction / sector) * sector
    aligned = hit + miss
    tail_aligned = access.aligned_bytes - repeats * aligned
    logical = max(min(aligned, floor(access.logical_bytes * fraction)), ceil((access.logical_bytes - tail_aligned) / repeats))
    dram = floor(access.dram_service_bytes * fraction)
    if tail:
        return replace(access, logical_bytes=access.logical_bytes - repeats * logical, aligned_bytes=tail_aligned,
                       hit_bytes=access.hit_bytes - repeats * hit, miss_bytes=access.miss_bytes - repeats * miss,
                       dram_service_bytes=access.dram_service_bytes - repeats * dram)
    return replace(access, logical_bytes=logical, aligned_bytes=aligned, hit_bytes=hit, miss_bytes=miss,
                   dram_service_bytes=dram)


def _vector_wave(
    reads: tuple[LeafStageSpec, ...],
    compute: tuple[LeafStageSpec, ...],
    writes: tuple[LeafStageSpec, ...],
    edges: tuple[SyncEdge, ...],
    tiles: _UbTiles,
) -> TileWaveSpec:
    # Iteration i reads tile i, computes tile i-1 and stores tile i-2.
    # The input slot becomes free after compute and the output slot after
    # store. The two queues can reuse their slots independently.
    read_ids, compute_ids, write_ids = ({stage.stage_id for stage in group} for group in (reads, compute, writes))
    intra = tuple(edge for edge in edges if any(
        edge.src_stage in group and edge.dst_stage in group for group in (read_ids, compute_ids, write_ids)
    ))
    roots = sorted(compute_ids - {edge.dst_stage for edge in intra})
    sinks = sorted(compute_ids - {edge.src_stage for edge in intra})
    lags = (
        *(SyncEdge(reads[-1].stage_id, root, "loop_lag", 1) for root in roots),
        *(SyncEdge(sink, dst, "loop_lag", 1) for sink in sinks for dst in (reads[0].stage_id, *sorted(write_ids), *roots)),
        *(SyncEdge(writer, root, "loop_lag", 1) for writer in sorted(write_ids) for root in roots),
    )

    count = tiles.count
    full = tiles.full_wave_fraction or 1 / count

    def tile(group: tuple[LeafStageSpec, ...], *, tail: bool = False) -> tuple[LeafStageSpec, ...]:
        fraction = 1 - (count - 1) * full if tail else full
        return tuple(replace(
            stage,
            work=replace(
                stage.work, aiv_ops=stage.work.aiv_ops * fraction,
                aiv_ops_by_dtype=tuple((dtype, amount * fraction) for dtype, amount in stage.work.aiv_ops_by_dtype),
                mte2_aiv_bytes=stage.work.mte2_aiv_bytes * fraction,
                extended=tuple(replace(term, amount=term.amount * fraction) for term in stage.work.extended),
            ),
            latency_ms=stage.latency_ms * fraction,
            hbm_accesses=tuple(_split_access(access, count, full, tail=tail) for access in stage.hbm_accesses),
        ) for stage in group)

    def phase(name: str, work: tuple[LeafStageSpec, ...], repeats: int = 1) -> WavePhaseSpec:
        ids = {stage.stage_id for stage in work}
        return WavePhaseSpec(name, work, tuple(
            edge for edge in (*intra, *lags) if edge.dst_stage in ids and (edge.iteration_lag or edge.src_stage in ids)
        ), repeat_count=repeats)

    load, transform, store = (tile(group) for group in (reads, compute, writes))
    tail_load, tail_compute, tail_store = (tile(group, tail=True) for group in (reads, compute, writes))
    phases = [phase("ub_fill", load), phase("ub_second", (*(tail_load if count == 2 else load), *transform))]
    steady_repeats = count - _STREAM_SLOTS - 1
    if steady_repeats > 0:
        phases.append(phase("ub_ping_pong", (*load, *transform, *store), steady_repeats))
    if count > 2:
        phases.append(phase("ub_last_read", (*tail_load, *transform, *store)))
    phases.extend((phase("ub_last_compute", (*tail_compute, *store)), phase("ub_drain", tail_store)))
    return TileWaveSpec(0, (0,), tuple(phases), slots_depth=_STREAM_SLOTS)


def _dma_stage(
    name: str, direction: Literal["read", "write"], logical_bytes: int, hw: ResolvedHardwareEnv,
    die: int, active: int, operand_port: Slot[PortName] = EMPTY_SLOT,
    *, stage_role: StageRole = StageRole.WORK,
) -> LeafStageSpec:
    arch = hw.microarch.value
    sector = arch.l2_sector_bytes
    copy = align_up(logical_bytes, sector)
    dram = align_up(logical_bytes, arch.hbm_burst_granule_bytes)
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == "read" else "mte3"
    caps = (PipeCapTerm(pipe, arch.chip_pipe_rate(pipe, active_units=Slot.of(active)) / 1_000),) if active else ()
    access = DirectionalHbmAccess(die, direction, logical_bytes, copy, 0, copy, sector, dram, pipe,
                                  operand_port=operand_port)
    return LeafStageSpec(name, caps=caps, hbm_accesses=(access,), stage_role=stage_role)


def _l2_reload(
    name: str, logical_bytes: int, hw: ResolvedHardwareEnv, die: int, active: int,
    operand_port: Slot[PortName] = EMPTY_SLOT, *, on_copy_pipe: bool = False,
) -> LeafStageSpec:
    stage = _dma_stage(name, "read", logical_bytes, hw, die, active, operand_port)
    access, = stage.hbm_accesses
    copied = logical_bytes if on_copy_pipe else access.aligned_bytes
    return replace(stage, hbm_accesses=(replace(
        access, aligned_bytes=copied, hit_bytes=copied, miss_bytes=0, dram_service_bytes=0,
        l2_hits_on_copy_pipe=on_copy_pipe,
    ),))


def _operand_dma(
    name: str, direction: Literal["read", "write"], size: int, ports: tuple[TensorPortContract, ...],
    hw: ResolvedHardwareEnv, die: int, active: int, *, stage_role: StageRole = StageRole.WORK,
) -> LeafStageSpec:
    accesses: list[DirectionalHbmAccess] = []
    separate_scales = _separate_scales(ports)
    for port in ports:
        if port.onchip_ub_resident:
            continue
        amount = min(size, port.physical_bytes + (0 if port.producer_op_id in separate_scales else port.scale_bytes))
        if amount:
            accesses.extend(_dma_stage(name, direction, amount, hw, die, active,
                                       Slot.of(PortName(port.port_name))).hbm_accesses)
            size -= amount
    stage = _dma_stage(name, direction, size, hw, die, active, stage_role=stage_role)
    return replace(stage, hbm_accesses=(*accesses, *stage.hbm_accesses) if size else tuple(accesses))


def _ub_stage(hw: ResolvedHardwareEnv, work: _VectorWork, active: int) -> LeafStageSpec:
    arch = hw.microarch.value
    quantities: tuple[tuple[ExtendedPipeName, int, WorkUnit], ...] = (
        ("ub_read_bytes", work.ub_read, "bytes"),
        ("ub_write_bytes", work.ub_write, "bytes"),
        ("pipe_v_issue", work.register_issues, "instructions"),
    )
    rates = dict(arch.pipe_rates_per_s)
    terms = tuple(PipeWorkTerm(pipe, count, unit) for pipe, count, unit in quantities if count and pipe in rates)
    caps = tuple(PipeCapTerm(term.pipe, arch.chip_pipe_rate(term.pipe, active_units=Slot.of(active)) / 1_000)
                 for term in terms)
    # Vector-API devices may expose UB copies through the cast primitive
    # instead of publishing distinct register load/store ports.
    ub_rate = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
    reload_ms = (max(work.ub_read, work.ub_write) / (active * ub_rate.value) * 1_000
                 if active and ub_rate.found and ub_rate.value and "ub_read_bytes" not in rates else 0.0)
    flag_ns = hw.primitive_band("P12_intracore_flag", "flag_ns").value_or(0.0)
    barrier = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier.value if barrier.found else 1_000_000_000 / arch.clock_hz
    sync_ms = (work.flags * flag_ns + work.barriers * barrier_ns) / 1_000_000
    return LeafStageSpec("ub_passes", ResourceWorkTerms(extended=terms), latency_ms=sync_ms + reload_ms,
                         caps=caps, keep_empty=bool(sync_ms or reload_ms))


def _directional_hbm_us(arch: DieMicroarchSpec, read: float, write: float) -> float:
    read_us = read / (arch.hbm_read_gbps * 1_000)
    write_us = write / (arch.hbm_write_gbps * 1_000)
    return hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)


def _mixed_copy_caps(hw: ResolvedHardwareEnv, read: float, write: float, rate: float) -> tuple[PipeCapTerm, ...]:
    arch = hw.microarch.value
    read_rate, write_rate, alpha = arch.hbm_read_gbps * 1e9, arch.hbm_write_gbps * 1e9, arch.hbm_rw_alpha
    if hw.rate_overlay.present:
        overlay = hw.rate_overlay.value
        if overlay.hbm_read_rate.status == "present":
            read_rate = overlay.hbm_read_rate.value
        if overlay.hbm_write_rate.status == "present":
            write_rate = overlay.hbm_write_rate.value
        if overlay.hbm_interleave_alpha.status == "present":
            alpha = overlay.hbm_interleave_alpha.value
    seconds = (read + write) / rate
    row_r, row_w = hbm_row_times(read / read_rate, write / write_rate, alpha)
    return (
        PipeCapTerm("hbm_r", row_r * read_rate / seconds / 1_000),
        PipeCapTerm("hbm_w", row_w * write_rate / seconds / 1_000),
    )


def _vector_invocation_floor_ms(arch: DieMicroarchSpec, *, norm: bool = False) -> float:
    if norm:
        norm_floor = next((ms for role, ms in reversed(arch.invocation_floors_ms) if role == "norm"), 0.0)
        if norm_floor > 0.0:
            return norm_floor
    return next((ms for role, ms in reversed(arch.invocation_floors_ms) if role == "vector"), 0.0)


def _vector_floor(hw: ResolvedHardwareEnv, *, work: bool) -> LowerBoundFloor:
    minimum = _vector_invocation_floor_ms(hw.microarch.value) if work else 0.0
    return LowerBoundFloor(minimum_ms=minimum, provenance="hardware_invocation" if minimum else "none")


def _affine_dma(
    name: str, direction: Literal["read", "write"], layout: BitAffineLayout,
    hw: ResolvedHardwareEnv, die: int, active: int, port: str,
    *, stage_role: StageRole = StageRole.WORK,
) -> LeafStageSpec:
    arch = hw.microarch.value
    logical = layout.payload_bytes if layout.dense else layout.accessed_bytes(1)
    sectors = layout.accessed_bytes(arch.l2_sector_bytes)
    dram = logical if layout.dense else layout.accessed_bytes(arch.hbm_burst_granule_bytes)
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == "read" else "mte3"
    caps = (PipeCapTerm(pipe, arch.chip_pipe_rate(pipe, active_units=Slot.of(active)) / 1_000),) if active else ()
    return LeafStageSpec(name, caps=caps, hbm_accesses=(DirectionalHbmAccess(
        die, direction, logical, sectors, 0, sectors, arch.l2_sector_bytes, dram, pipe,
        operand_port=Slot.of(PortName(port)),
    ),) if logical else (), stage_role=stage_role)


def _affine_program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, transfer: AffineTransfer) -> LeafExecutionProgram:
    abi = op.abi_binding
    arch = hw.microarch.value
    die = op.occurrence_key[2]
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    touched = max(transfer.source.payload_bytes, transfer.destination.payload_bytes)
    active = min(ceil(touched / arch.l2_sector_bytes), len(stream.aiv_core_partition) or arch.aiv_count)
    read = _affine_dma("read", "read", transfer.source, hw, die, active, "src", stage_role=StageRole.DMA_READ)
    write = _affine_dma("write", "write", transfer.destination, hw, die, active, "output", stage_role=StageRole.DMA_WRITE)
    accesses = (*read.hbm_accesses, *write.hbm_accesses)
    reads = sum(access.dram_service_bytes for access in read.hbm_accesses)
    writes = sum(access.dram_service_bytes for access in write.hbm_accesses)
    load = sum(access.aligned_bytes for access in read.hbm_accesses)
    store = sum(access.aligned_bytes for access in write.hbm_accesses)
    stages: list[LeafStageSpec] = []
    compute = ResourceWorkTerms()
    compute_us = 0.0
    if transfer.kind == "Cast" and accesses:
        owners = (stream.aiv_core_partition or tuple(range(arch.aiv_count)))[:active]
        cast = vector_cast("cast", "src", transfer.destination.shape,
                           DTypeCode(transfer.source.dtype), DTypeCode(transfer.destination.dtype))
        math_stages, compute, compute_us = vector_term_stages((cast,), hw, owners)
        stages = [read, *math_stages, write]
    hbm_us = _directional_hbm_us(arch, reads, writes)
    if transfer.kind != "Cast" and accesses:
        total_rate = 0.0
        if (transfer.kind in {"Slice", "ViewCopy", "ContiguousTensorMove"} and reads == writes > 0
                and transfer.source.payload_bytes == transfer.destination.payload_bytes):
            total_rate = hw.primitive_band("P01_datacopy", "hbm_rw11_bytes_per_s").value_or(0.0)
        if hw.soc_arch == "A5":
            for layout, size in ((transfer.source, reads), (transfer.destination, writes)):
                if size and not layout.dense:
                    rate = _affine_burst_rate(layout, hw, active)
                    if rate:
                        rate *= (reads + writes) / size
                        total_rate = min(total_rate, rate) if total_rate else rate
        bus_caps = _mixed_copy_caps(hw, reads, writes, total_rate) if total_rate else ()
        if total_rate:
            hbm_us = max(hbm_us, (reads + writes) * 1e6 / total_rate)
        stages = [LeafStageSpec("transfer", coupled=True, caps=(*read.caps, *write.caps, *bus_caps), hbm_accesses=accesses,
                                stage_role=StageRole.TRANSFER)]
    capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "AIV", capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", replace(
            compute, mte2_aiv_bytes=load, mte3_bytes=store, hbm_read_bytes=reads, hbm_write_bytes=writes,
        ), lineage, stream, emitted_ports=op.output_ports, stages=tuple(stages),
        sync_edges=tuple(SyncEdge(first.stage_id, second.stage_id) for first, second in pairwise(stages)),
        floor=_vector_floor(hw, work=bool(accesses)),
        memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, l2_miss_bytes=load + store,
                                          hbm_read_bytes=ceil(reads), hbm_write_bytes=ceil(writes)),
    )


def _affine_burst_rate(layout: BitAffineLayout, hw: ResolvedHardwareEnv, active: int) -> float:
    arch = hw.microarch.value
    burst = arch.hbm_burst_granule_bytes
    spans = layout.byte_runs(burst)
    if len(spans) != 1:
        return 0.0
    _, pitch, count, row = spans[0]
    points = tuple(sorted(
        (point.stride_bytes, point.bps_p50) for point in hw.primitive_binding.strided_cold_surface
        if point.row_bytes == row and point.l2_cached
    ))
    if count <= 1:
        return 0.0
    if not points:
        rate = hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(arch.hbm_read_gbps * 1e9)
    elif pitch <= points[0][0]:
        rate = points[0][1]
    else:
        rate = points[-1][1]
        for (lo, low), (hi, high) in pairwise(points):
            if lo < pitch <= hi:
                rate = low + (high - low) * log2(pitch / lo) / log2(hi / lo)
                break
    return rate * min(active, count) / arch.aiv_count


def _indexed_layout(index: BitAffineIndexMap, port: TensorPortContract) -> BitAffineLayout:
    return BitAffineLayout(
        port.producer_op_id or port.port_name, port.physical_bytes * 8, index.elem_bits,
        index.base_offset_bits, index.domain_shape, index.stride_bits, index.elem_bits, parse_dtype_code(port.dtype),
    )


def _ssa_ub_tiles(program: VectorSemantics, owners: int, units: int, capacity: int) -> _UbTiles:
    input_names = {name.value for name, _ in program.inputs}
    output_names = {name.value for name, _ in program.outputs}
    extents = {
        name.value: (
            prod(port.physical_shape) if (
                program.independent_rows and port.logical_shape[:1] != (units,)
                and port.physical_shape[:1] == (units,)
            ) else prod(port.logical_shape),
            port.dtype,
        )
        for name, port in program.inputs
    }
    extents.update((term.result, (prod(term.output_shape), term.output_dtype)) for term in program.terms)
    shared = {
        name.value for name, port in program.inputs
        if program.independent_rows and port.logical_shape[:1] != (units,) and port.physical_shape[:1] != (units,)
    }
    aliases = {name: name for name in input_names}
    last_use: dict[str, int] = {}
    for index, term in enumerate(program.terms):
        refs = tuple(aliases[arg] for arg in term.operands if isinstance(arg, str))
        for ref in refs:
            last_use[ref] = index
        if program.independent_rows and refs and all(ref in shared for ref in refs):
            shared.add(term.result)
        if (term.result not in output_names and len(refs) == 1
                and (term.kind == "broadcast" or (term.kind == "indexed_move" and term.operation == "slice"))):
            aliases[term.result] = refs[0]
        else:
            aliases[term.result] = term.result
    last_use.update((name, len(program.terms)) for name in output_names)

    def peak(tile: int, slots: int) -> int:
        size = {}
        for name, (elements, dtype) in extents.items():
            item = _bytes_per_element(dtype)
            per_tile = elements if name in shared else (elements * tile + units - 1) // units
            size[name] = align_up(ceil(per_tile * item), _UB_BLOCK_BYTES)
        live = {name for name in input_names if name in last_use}
        queued = (slots - 1) * sum(size[name] for name in live | output_names)
        maximum = queued + sum(size[name] for name in live)
        for index, term in enumerate(program.terms):
            if aliases[term.result] == term.result:
                live.add(term.result)
            maximum = max(maximum, queued + sum(size[name] for name in live))
            live = {name for name in live if name in last_use and last_use[name] > index}
        return maximum

    owner_units = ceil(units / owners)
    full_peak = peak(owner_units, 1)
    if full_peak <= capacity:
        return _UbTiles(1, full_peak, len(input_names | output_names))
    if peak(1, _STREAM_SLOTS) > capacity:
        raise ModelingError("vector_ssa_minimum_tile_exceeds_ub")
    lo, hi = 1, owner_units
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if peak(middle, _STREAM_SLOTS) <= capacity:
            lo = middle
        else:
            hi = middle - 1
    return _UbTiles(ceil(units / (owners * lo)), peak(lo, _STREAM_SLOTS),
                    len(input_names | output_names), owners * lo / units)


_SSA_PIPES: tuple[tuple[str, PrimitiveId, str], ...] = (
    ("alu", "P07_vec_alu", "vec_alu_ops_per_s_per_aiv"),
    ("sfu", "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv"),
    ("reduce", "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv"),
    ("cast", "P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv"),
    ("sort", "P10_sort_topk", "sort_elems_per_s_per_aiv"),
)
_SSA_PIPE_RATES = MappingProxyType({pipe: (primitive, metric) for pipe, primitive, metric in _SSA_PIPES})


def vector_program_ub_peak(program: VectorSemantics, owners: int, usable_bytes: int) -> int:
    elements = max((prod(term.iteration_shape) for term in program.terms), default=0)
    quantum = max((term.reduction_extent for term in program.terms), default=1)
    units = program.independent_rows or ceil(elements / max(1, quantum))
    return _ssa_ub_tiles(program, min(owners, units), units, usable_bytes).ub_bytes if owners and units else 0


def vector_term_stages(
    terms: tuple[VectorTermBinding, ...], hw: ResolvedHardwareEnv, owners: tuple[int, ...],
) -> tuple[tuple[LeafStageSpec, ...], ResourceWorkTerms, float]:
    """Issue SSA instructions on their measured per-AIV pipes."""
    if not owners:
        return (), ResourceWorkTerms(), 0.0
    peaks = dict(hw.vector_peaks_tflops)
    arch = hw.microarch.value
    stages = []
    by_precision: dict[ComputePrecision, float] = {}
    service_us = 0.0
    for term in terms:
        pipe = term.pipe_work
        if pipe == "move" or not term.operations:
            continue
        primitive, metric = _SSA_PIPE_RATES[pipe]
        mode = "sort32_mrgsort4" if pipe == "sort" else ""
        precision = _compute_precision(term.dtype)
        if precision not in peaks:
            precision = "fp32"
        peak = peaks[precision]
        rate = peak * _FLOPS_PER_TFLOP / arch.aiv_count
        measured = hw.primitive_band(primitive, metric, mode=mode)
        if not measured.found:
            measured = hw.primitive_band(primitive, metric, mode=mode, stat="certified_upper_capacity")
        operations = term.operations
        if pipe == "sort":
            operations = sort32_topk_work(operations // term.reduction_extent, term.reduction_extent)
        if measured.found and measured.value > 0:
            item_bytes = max(_bytes_per_element(term.conversion.value.src_dtype),
                             _bytes_per_element(term.conversion.value.dst_dtype)) if term.conversion.present else 1
            rate = min(rate, measured.value / item_bytes)
        if term.dtype == DTypeCode.INT64:
            rate *= _FP32_BYTES / _bytes_per_element(term.dtype)
        chip_rate = rate * len(owners)
        service_us += operations * 1e6 / chip_rate
        by_precision[precision] = by_precision.get(precision, 0) + operations
        stages.append(LeafStageSpec(
            term.result, ResourceWorkTerms(aiv_ops=operations, aiv_ops_by_dtype=((precision, operations),)),
            caps=(PipeCapTerm("aiv", chip_rate * peaks["vector"] / peak / 1_000),),
            placement=(PipePlacement("aiv", owners),),
        ))
    return tuple(stages), ResourceWorkTerms(
        aiv_ops=sum(by_precision.values()), aiv_ops_by_dtype=tuple(by_precision.items()),
    ), service_us


def _ssa_program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, program: VectorSemantics) -> LeafExecutionProgram:
    abi = op.abi_binding
    arch = hw.microarch.value
    die = op.occurrence_key[2]
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    installed = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    single = program.terms[0] if len(program.terms) == 1 else None
    if (single is not None and single.kind == "indexed_move" and single.operation in {"copy", "slice"}
            and program.inputs and program.outputs and 0 not in single.output_shape
            and program.inputs[0][1].dtype == program.outputs[0][1].dtype):
        src_port = program.inputs[0][1]
        src_bits = round(8 * _bytes_per_element(src_port.dtype))
        src_index = single.source_index.value_or(BitAffineIndexMap(
            single.iteration_shape, 0, BitAffineIndexMap.dense_strides(single.iteration_shape, src_bits), src_bits,
        ))
        src = _indexed_layout(src_index, src_port)
        src_layout = (
            op.inputs[-1] if (abi.aclnn_symbol == cann_symbols.InplaceCopy and len(op.inputs) == 2)
            else (op.inputs[0] if op.inputs else None)
        )
        if single.operation == "copy" and src_layout is not None and src_layout.affine_view.present:
            src = src_layout.affine_view.value
        dst_port = program.outputs[0][1]
        dst_bits = round(8 * _bytes_per_element(dst_port.dtype))
        index = single.destination_index.value_or(BitAffineIndexMap(
            single.output_shape, 0, BitAffineIndexMap.dense_strides(single.output_shape, dst_bits), dst_bits,
        ))
        dst = _indexed_layout(index, dst_port)
        if single.operation == "copy" and op.outputs and op.outputs[0].affine_view.present:
            dst = op.outputs[0].affine_view.value
        return _affine_program(op, hw, AffineTransfer(
            "Slice" if single.operation == "slice" else "ViewCopy", src, dst, abi.aclnn_symbol,
        ))
    elements = max((prod(term.iteration_shape) for term in program.terms), default=0)
    tile_quantum = max((term.reduction_extent for term in program.terms), default=1)
    units = program.independent_rows or ceil(elements / max(1, tile_quantum))
    usable_ub = arch.ub_bytes
    if abi.abi_id == "SituMxQuant" and units and program.outputs:
        rows, columns = program.outputs[0][1].logical_shape
        blocks = ceil(columns / _SITU_MX_COLUMN_TILE)
        row_owners = min(rows, len(installed))
        column_owners = min(blocks, len(installed) // row_owners)
        owners = installed[:row_owners * column_owners]
        if columns % _SITU_MX_COLUMN_TILE == 0:
            units = rows * blocks
        usable_ub -= _SITU_MX_UB_RESERVATION
    elif abi.aclnn_symbol in _GELU or abi.implementation_id in _GELU:
        elem_bytes = _bytes_per_element(program.outputs[0][1].dtype) if program.outputs else _FP32_BYTES
        owners = installed[:max(1, ceil(elements * elem_bytes / _CACHE_LINE_BYTES))]
    elif program.independent_rows or tile_quantum > 1:
        owners = installed[:units]
    else:
        owners = installed[:min(units, ceil(elements / (_UB_BLOCK_BYTES // _FP32_BYTES)))]
    capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
    stages, work, vector_us = vector_term_stages(program.terms, hw, owners)

    def traffic(direction: Literal["read", "write"], ports: tuple[tuple[PortName, TensorPortContract], ...]) -> LeafStageSpec:
        role = StageRole.DMA_READ if direction == "read" else StageRole.DMA_WRITE
        stage = LeafStageSpec(direction, stage_role=role)
        accesses: list[DirectionalHbmAccess] = []
        for _, port in ports:
            if not port.physical_bytes or (direction == "read" and port.onchip_ub_resident):
                continue
            dma = _dma_stage(direction, direction, port.physical_bytes, hw, die, len(owners),
                             Slot.of(PortName(port.port_name)), stage_role=role)
            accesses.extend(dma.hbm_accesses)
            stage = replace(dma, placement=(PipePlacement("mte2_aiv" if direction == "read" else "mte3", owners),))
        return replace(stage, hbm_accesses=tuple(accesses))

    read, write = traffic("read", program.inputs), traffic("write", program.outputs)
    body: tuple[LeafStageSpec, ...] = stages
    if read.hbm_accesses:
        body = (read, *body)
    if write.hbm_accesses:
        body = (*body, write)
    pad_two_launch = (
        body and owners and {"MemSet", "PadV3"}.issubset(abi.device_kernel_expansion)
        and len(program.terms) == 2 and program.terms[-1].operation == "pad"
    )
    if pad_two_launch:
        padding, copy = program.terms
        padding_bytes = ceil(prod(padding.iteration_shape) * _bytes_per_element(padding.dtype))
        payload_bytes = ceil(prod(copy.iteration_shape) * _bytes_per_element(copy.dtype))
        initialize = _dma_stage("pad_initialize", "write", padding_bytes, hw, die, len(owners))
        payload = _dma_stage("write", "write", payload_bytes, hw, die, len(owners), stage_role=StageRole.DMA_WRITE)
        initialize = replace(initialize, placement=(PipePlacement("mte3", owners),))
        write = replace(payload, placement=write.placement)
        body = (*stages, initialize, *((read,) if read.hbm_accesses else ()), write)
    writes = tuple(access for stage in body for access in stage.hbm_accesses if access.direction == "write")
    read_bytes = sum(access.dram_service_bytes for access in read.hbm_accesses)
    write_bytes = sum(access.dram_service_bytes for access in writes)
    loads = sum(access.aligned_bytes for access in read.hbm_accesses)
    stores = sum(access.aligned_bytes for access in writes)
    hbm_us = _directional_hbm_us(arch, read_bytes, write_bytes)
    tiles = _ssa_ub_tiles(program, len(owners), units, usable_ub) if owners else _UbTiles(1, 0, 0)
    edges = tuple(SyncEdge(left.stage_id, right.stage_id) for left, right in pairwise(body))
    waves = (_vector_wave((read,), stages, (write,), edges, tiles),) if (
        not pad_two_launch and tiles.count > 1 and stages and read.hbm_accesses and write.hbm_accesses
    ) else ()
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "AIV", capture, TheoreticalLowerBound(vector_us, hbm_us, 0.0, l_star_us=max(vector_us, hbm_us)),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    floor = _vector_floor(hw, work=bool(body))
    if body and {"MemSet", "PadV3"}.issubset(abi.device_kernel_expansion):
        floor = replace(floor, minimum_ms=2 * floor.minimum_ms)
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag",
        replace(work, mte2_aiv_bytes=loads, mte3_bytes=stores, hbm_read_bytes=read_bytes, hbm_write_bytes=write_bytes),
        lineage, stream, emitted_ports=op.output_ports, stages=() if waves else body,
        sync_edges=() if waves else edges, tile_waves=waves, floor=floor,
        memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, ub_peak_bytes=tiles.ub_bytes,
                                         l2_miss_bytes=loads + stores, hbm_read_bytes=ceil(read_bytes),
                                         hbm_write_bytes=ceil(write_bytes)),
    )


@dataclass(frozen=True, slots=True)
class VectorPhysicsKernel:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """[Cohesive-Pipeline] Lower a typed vector_norm PhysicalKernelOp into staged AIV execution."""
        spec = op.spec
        if spec.kind != "vector_norm" or op.hccl_group.present:
            raise ValueError(f"vector_leaf_binding_mismatch:{op.occurrence_key}")
        abi = op.validate_executable_abi()
        if spec.rotary.present and abi.implementation_id != _SPLIT_QKV_ROPE and not (
            abi.launch_path == "triton"
            and op.logical_attrs.native_kind == Slot.of(SymbolName(abi.aclnn_symbol))
        ):
            raise ValueError(f"vector_leaf_binding_mismatch:{op.occurrence_key}")
        if not hw.microarch.present:
            raise ValueError("vector_requires_die_microarchitecture")
        if spec.triton_program.present:
            return evaluate_triton_program(spec.triton_program.value, hw, op=op)
        if abi.implementation_id in _VECTOR_TRITON_IDS:
            return evaluate_triton_program(triton_program_for_op(op), hw, op=op)
        if spec.affine_transfer.present:
            return _affine_program(op, hw, spec.affine_transfer.value)
        if spec.vector_terms.present:
            return _ssa_program(op, hw, spec.vector_terms.value)
        if (ssa := _small_op_ssa(spec, op)) is not None:
            return _ssa_program(op, hw, ssa)
        if _is_arch35_mx_tail(spec, op, hw):
            return _mx_tail_program(spec, op, hw)
        arch = hw.microarch.value
        work = _vector_work(spec, op, hw)
        pad_two_launch = spec.pad_two_launch or {"MemSet", "PadV3"}.issubset(abi.device_kernel_expansion)
        precision: ComputePrecision = (
            "fp32" if abi.implementation_id == _GDN_GATING else _compute_precision(spec.compute_dtype)
        )
        peaks = dict(hw.vector_peaks_tflops)
        vector_peak = peaks[precision] if precision in peaks else peaks["vector"]
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        active = min(work.active_cores, len(stream.aiv_core_partition) or arch.aiv_count)
        streaming = active > 0 and (work.native_tiles.present or (
            abi.implementation_id in _STREAMING and not (hw.soc_arch == "A5" and abi.implementation_id in _ADD_RMS_DYNAMIC_QUANT)
        ))
        input_format = canonical_format(spec.input_dtype)
        cast_precision: ComputePrecision | None = None
        if streaming and input_format in {"bf16", "fp16"}:
            cast_precision = "bf16" if input_format == "bf16" else "fp16"
        tiles = work.native_tiles.value if work.native_tiles.present else (
            _stream_tiles(spec, abi.implementation_id, active, arch.ub_bytes) if streaming else None
        )
        pipelined = bool(tiles and tiles.count > 1 and work.read and work.write
                         and not (work.spill_bytes or pad_two_launch
                                  or any(event.wait_stage for event in stream.wait_events)
                                  or any(event.signal_stage for event in stream.signal_events)))
        if pipelined and tiles:
            work = replace(work, ub_bytes=tiles.ub_bytes, owner_dma=True)
        elif tiles and tiles.ub_bytes > work.ub_bytes:
            work = replace(work, ub_bytes=tiles.ub_bytes)
        read, write = ceil(work.read), ceil(work.write)
        if min(read, write) < 0:
            raise ValueError("vector_port_traffic_exceeds_input_geometry")
        stages: list[LeafStageSpec] = []
        parallel_edges: list[SyncEdge] = []
        parallel_stages: list[LeafStageSpec] = []
        die = op.occurrence_key[2]
        dma_owners = active if work.owner_dma else 0
        clock = arch.nominal_clock_hz or arch.clock_hz
        cycle_ms = 1000 / clock if clock else 0.0
        load_startup = work.load_issues * _MTE2_ISSUE_CYCLES * cycle_ms
        store_startup = work.store_issues * _MTE3_ISSUE_CYCLES * cycle_ms
        read_indices: set[int] = set()
        write_indices: set[int] = set()
        parallel_write_indices: set[int] = set()
        if read:
            read_stage = _operand_dma("read", "read", read - work.auxiliary_read, op.input_ports, hw, die, dma_owners,
                                      stage_role=StageRole.DMA_READ)
            if work.auxiliary_read:
                auxiliary = _dma_stage("auxiliary", "read", work.auxiliary_read, hw, die, dma_owners)
                read_stage = replace(read_stage, hbm_accesses=read_stage.hbm_accesses + auxiliary.hbm_accesses)
            read_indices.add(len(stages))
            stages.append(replace(read_stage, latency_ms=load_startup))
        unrecorded_reload = work.parameter_reload_bytes
        if work.parameter_reload_bytes:
            # Each owner issues its own parameter copy. Only the first copy
            # contributes compulsory HBM bytes to the norm/gating floor.
            rate = hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core")
            owners = (len(stream.aiv_core_partition) or arch.aiv_count) if abi.implementation_id == _GDN_GATING else active
            caps = (PipeCapTerm("mte2_aiv", rate.value * owners / 1_000),) if rate.found and rate.value else ()
            gamma = next((port for port in op.input_ports if port.port_name in {"gamma", "weight"}
                          and not port.onchip_ub_resident), None)
            read_indices.add(len(stages))
            if gamma is not None and (abi.implementation_id in _ADD_RMS or abi.aclnn_symbol in _ADD_RMS):
                reload = _l2_reload("parameter_reload", work.parameter_reload_bytes, hw, die, dma_owners,
                                    Slot.of(PortName(gamma.port_name)), on_copy_pipe=True)
                stages.append(replace(reload, caps=caps))
                unrecorded_reload = 0
            else:
                stages.append(LeafStageSpec("parameter_reload", ResourceWorkTerms(
                    mte2_aiv_bytes=work.parameter_reload_bytes,
                ), caps=caps))
        ub_predecessor = stages[-1].stage_id if stages else None
        residual_ports = tuple(port for port in op.output_ports if port.port_name in {"x", "residual"})
        if work.residual_write:
            add = _VectorWork(alu=work.residual_add, casts=work.residual_casts)
            _compute_stages(stages, hw, add, precision, vector_peak, active, False,
                            prefix="residual_", cast_precision=cast_precision)
            residual = _operand_dma("residual_store", "write", work.residual_write, residual_ports, hw, die, dma_owners,
                                    stage_role=StageRole.RESIDUAL_STORE)
            parallel_write_indices.add(len(parallel_stages))
            parallel_stages.append(residual)
            parallel_edges.append(SyncEdge(stages[-1].stage_id, residual.stage_id))
        compute = replace(
            work, alu=work.alu - work.residual_add, special=work.special - work.quant_special,
            casts=work.casts - work.quant_casts - work.residual_casts,
        )
        if work.control_cycles:
            stages.append(LeafStageSpec("tile_control", latency_ms=work.control_cycles * cycle_ms, keep_empty=True))
        _compute_stages(stages, hw, compute, precision, vector_peak, active,
                        spec.deepselect_topk.present, cast_precision=cast_precision)
        extended: tuple[PipeWorkTerm, ...] = ()
        ub_overlap: str | None = None
        if work.ub_read or work.ub_write or work.register_issues or work.flags or work.barriers:
            ub_stage = _ub_stage(hw, work, active)
            extended = ub_stage.work.extended
            if ub_stage.keep_empty or extended:
                if work.overlap_ub:
                    parallel_stages.append(ub_stage)
                    ub_overlap = ub_stage.stage_id
                    if ub_predecessor:
                        parallel_edges.append(SyncEdge(ub_predecessor, ub_stage.stage_id))
                else:
                    stages.append(ub_stage)
        if work.spill_bytes:
            stages.append(_dma_stage("scratch_store", "write", work.spill_bytes, hw, die, dma_owners))
            # The non-full register template immediately reads its own
            # per-core slot after MTE3->MTE2. Bound residency by these slots,
            # which are reused across row rounds.
            if hw.soc_arch == "A5" and work.workspace_bytes <= arch.l2_bytes * arch.l2_effective_fraction:
                stages.append(_l2_reload("scratch_reload", work.spill_bytes, hw, die, dma_owners))
            else:
                stages.append(_dma_stage("scratch_reload", "read", work.spill_bytes, hw, die, dma_owners))
        if work.quant_casts:
            quant = _VectorWork(special=work.quant_special, casts=work.quant_casts)
            _compute_stages(stages, hw, quant, precision, vector_peak, active, False,
                            prefix="quant_", cast_precision=cast_precision)
        if write > work.residual_write:
            outputs = tuple(port for port in op.output_ports if not work.residual_write or port not in residual_ports)
            write_stage = _operand_dma("write", "write", write - work.residual_write, outputs, hw, die, dma_owners,
                                       stage_role=StageRole.DMA_WRITE)
            write_indices.add(len(stages))
            stages.append(replace(write_stage, latency_ms=store_startup))
            if ub_overlap is not None:
                parallel_edges.append(SyncEdge(ub_overlap, write_stage.stage_id))
        accesses = tuple(access for stage in (*stages, *parallel_stages) for access in stage.hbm_accesses)
        hit = sum(access.hit_bytes for access in accesses)
        read_copy = sum(access.aligned_bytes for access in accesses if access.direction == "read")
        write_copy = sum(access.aligned_bytes for access in accesses if access.direction == "write")
        read_dram = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == "read"))
        total_write = ceil(sum(access.dram_service_bytes for access in accesses if access.direction == "write"))
        precision_work: dict[ComputePrecision, float] = {}
        for stage in stages:
            for dtype, amount in stage.work.aiv_ops_by_dtype:
                precision_work[dtype] = precision_work.get(dtype, 0.0) + amount
        total = ResourceWorkTerms(
            aiv_ops=sum(precision_work.values()), aiv_ops_by_dtype=tuple(precision_work.items()),
            mte2_aiv_bytes=read_copy + unrecorded_reload,
            mte3_bytes=write_copy,
            hbm_read_bytes=read_dram, hbm_write_bytes=total_write, l2_bytes=hit, extended=extended,
        )
        metadata = abi.implementation_id == "gbsa_metadata"
        if metadata:
            if stages:
                stages = [replace(stage, stage_role=StageRole.AICPU) for stage in stages]
            else:
                stages = [LeafStageSpec("gbsa_metadata", keep_empty=True, stage_role=StageRole.AICPU)]
        # Pointwise and copy kernels are bounded by their issued device work.
        # On A2/A3, retain P15 aiv_first_issue_ns when sealed rather than dropping to 0.
        is_norm = (
            spec.variant in _NORM
            or abi.implementation_id in _ADD_RMS | _ADD_RMS_BIAS | _ADD_RMS_DYNAMIC_QUANT
            or abi.implementation_id in {_RMS_NORM, _GATED_LAYER_NORM, cann_symbols.LayerNorm}
        )
        service_bounded = hw.soc_arch in {"A2", "A3"} and _flat_stream(spec, abi.implementation_id)
        vector_floor_ms = _vector_invocation_floor_ms(arch, norm=is_norm)
        if not stages or metadata:
            floor_ms = 0.0
        elif service_bounded:
            first_issue_ns = hw.primitive_band("P15_rts_stars", "aiv_first_issue_ns").value_or(0.0)
            floor_ms = min(vector_floor_ms, first_issue_ns / _NS_PER_MS) if first_issue_ns > 0.0 else 0.0
        else:
            floor_ms = vector_floor_ms
        # Device first-issue is owned by the STARS queue or graph replay.
        # The leaf retains just queue setup and the hardware invocation floor.
        prologue: tuple[LeafStageSpec, ...] = ()
        if tiles or work.control_cycles:
            # Queue control depends on DMA issue and UB handoff per entry.
            queue_entries = 0
            if tiles:
                queue_entries = _STREAM_SLOTS * tiles.queue_planes
            elif abi.implementation_id == _SPLIT_QKV_ROPE and arch.simt_supported:
                queue_entries = _STREAM_SLOTS * _ROPE_QKV_QUEUES
            elif abi.implementation_id == _GDN_GATING:
                queue_entries = _GDN_INDEX_PLANES + _GDN_LOAD_COUNT + _GDN_STORE_COUNT
            handoff = _MTE2_ISSUE_CYCLES + _MTE3_ISSUE_CYCLES + 2 * _VECTOR_DEPENDENCY_CYCLES
            queue_cycles = queue_entries * _QUEUE_CONTROL_TRANSITIONS * handoff
            if queue_cycles:
                prologue = (LeafStageSpec("aiv_prologue", latency_ms=queue_cycles * cycle_ms, keep_empty=True),)
        if pad_two_launch and write:
            floor_ms += vector_floor_ms
        hbm_us = _directional_hbm_us(arch, read_dram, total_write)
        compute_us = total.vector_time_us(peaks)
        capture = op.capture_eligibility.value_or(CaptureEligibility(True, op.capture_mode, "device_kernel"))
        bound = TheoreticalLowerBound(compute_us, hbm_us, 0.0,
                                      l_star_us=max(compute_us, hbm_us))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id,
            abi.aclnn_symbol, "AICPU" if metadata else "AIV", capture, bound, hw.primitive_binding.manifest_sha256,
            abi.upstream_source_ref,
        )
        body = (*stages, *parallel_stages)
        edges = (*tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)), *parallel_edges)
        wave_reads = tuple(stage for i, stage in enumerate(stages) if i in read_indices)
        wave_writes = (
            *(stage for i, stage in enumerate(stages) if i in write_indices),
            *(stage for i, stage in enumerate(parallel_stages) if i in parallel_write_indices),
        )
        wave_compute = (
            *(stage for i, stage in enumerate(stages) if i not in read_indices and i not in write_indices),
            *(stage for i, stage in enumerate(parallel_stages) if i not in parallel_write_indices),
        )
        waves = (_vector_wave(wave_reads, wave_compute, wave_writes, edges, tiles),) if pipelined and tiles else ()
        prologue_edges = tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(prologue))
        if prologue and stages and not waves:
            edges = (SyncEdge(prologue[-1].stage_id, stages[0].stage_id), *edges)
        kv_kind = spec.kv_pointwise_kind
        useful_flops: Metric[tuple[tuple[ComputePrecision, float], ...]] = Metric.unobserved()
        if kv_kind.present:
            useful_flops = Metric.present(
                ((precision, spec.rows * spec.width),) if kv_kind.value in _KV_AFFINE_ARITHMETIC else (),
            )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag", total, lineage, stream,
            emitted_ports=op.output_ports, stages=prologue if waves else (*prologue, *body),
            sync_edges=prologue_edges if waves else (*prologue_edges, *edges), tile_waves=waves,
            floor=LowerBoundFloor(minimum_ms=floor_ms, provenance="hardware_invocation" if floor_ms else "none"),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=max(op.workspace_bytes, work.workspace_bytes),
                                              ub_peak_bytes=work.ub_bytes,
                                              l2_hit_bytes=hit, l2_miss_bytes=read_copy + write_copy - hit,
                                              hbm_read_bytes=read_dram, hbm_write_bytes=total_write),
            useful_flops=useful_flops,
        )


def _compute_stages(
    stages: list[LeafStageSpec], hw: ResolvedHardwareEnv, work: _VectorWork, precision: ComputePrecision,
    peak: float, active: int, deepselect: bool, *, prefix: str = "", cast_precision: ComputePrecision | None = None,
) -> None:
    primitives: tuple[tuple[str, float, PrimitiveId, str, str | None], ...] = (
        ("alu", work.alu, "P07_vec_alu", "vec_alu_ops_per_s_per_aiv", None),
        ("reduce", work.reduction, "P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", None),
        ("sfu", work.special, "P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", None),
        ("cast", work.casts, "P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv", None),
        ("sort", work.sort, "P10_sort_topk", "sort_elems_per_s_per_aiv",
         "masked_hist256" if deepselect else "sort32_mrgsort4"),
    )
    arch = hw.microarch.value
    peaks = dict(hw.vector_peaks_tflops)
    for name, count, primitive, metric, mode in primitives:
        if not count:
            continue
        band = hw.primitive_band(primitive, metric, mode=mode or "")
        if not band.found and mode is not None:
            band = hw.primitive_band(primitive, metric, mode=mode, stat="certified_upper_capacity")
        dtype = cast_precision if name == "cast" and cast_precision else precision
        stage_peak = peaks.get(dtype, peak)
        service_per_s = stage_peak * _FLOPS_PER_TFLOP / arch.aiv_count
        if band.found:
            rate = band.value / _FP32_BYTES if name == "cast" else band.value
            service_per_s = min(service_per_s, rate)
        # Replay measures vector service in generic-vector operations per ms.
        service_per_ms = service_per_s * (peaks["vector"] / stage_peak) / 1_000
        chip_service = arch.resolve_chip_rate(service_per_ms, "per_aiv", active_units=Slot.of(max(1, active)))
        chip_service *= work.lane_utilization
        stages.append(LeafStageSpec(
            prefix + name, ResourceWorkTerms(aiv_ops=count, aiv_ops_by_dtype=((dtype, count),)),
            caps=(PipeCapTerm("aiv", chip_service, rate_scope="chip_total"),),
        ))


VECTOR_DESCRIPTOR = LeafKernelDescriptor(
    "vector", frozenset({"vector_norm"}),
    frozenset({
        "ssa_vector",
        "add_rmsnorm", SpecializedVectorAbi.UNIT_OFFSET_RMS, *_SWIGLU, "ring_attention_update",
        cann_symbols.Index, "embedding", "tensor_fill", cann_symbols.InplaceZero, "constant_pad_nd",
        cann_symbols.Cast, cann_symbols.InplaceCopy, cann_symbols.Cat, cann_symbols.LayerNorm, cann_symbols.Silu,
        "l2norm_fwd_kernel2_loop", "_layer_norm_fwd_1pass_kernel_npu",
        cann_symbols.Add, cann_symbols.Adds, cann_symbols.Mul, cann_symbols.Muls, cann_symbols.GeGlu, cann_symbols.GatherV2,
        cann_symbols.Gather, cann_symbols.Sort, cann_symbols.MoeTokenPermute, cann_symbols.InplaceMaskedFillScalar,
        cann_symbols.IndexSelect, cann_symbols.ScatterNdUpdate, "_flash_attention_gate_kernel",
        "_quantize_indexer_query_kernel", "_quantize_mxfp4_indexer_kernel",
        "_engram_req_index_kernel", "_engram_host_uva_gather_dequant_kernel", "_lookup",
        _RMS_NORM, *_ADD_RMS, *_DYNAMIC_QUANT,
        *_ADD_RMS_BIAS, *_ADD_RMS_DYNAMIC_QUANT,
        cann_symbols.AddRmsNormDynamicMxQuant,
        cann_symbols.DynamicBlockQuantV2, cann_symbols.DynamicMxQuant, _SWIGLU_QUANT,
        cann_symbols.AddRmsNormDynamicQuantV2, cann_symbols.Gelu,
        cann_symbols.NonzeroV2, cann_symbols.SearchSorted, _SOFTPLUS,
        _TILE_SWIGLU, _TILE_RMS,
        "_probabilistic_rejection_kernel", "declared_sampling", "route_normalize",
        "ngram_gpu_scan", "ngram_gpu_propose", "_prepare_commit_plan_kernel", "_compact_conv_state_kernel",
        _SPLIT_QKV_ROPE, TRITON_QK_NORM_ROPE_CACHE_ABI, _GDN_GATING,
        "deepselect_topk_bf16", "deepselect_topk_fp32",
        "gbsa_metadata", "_pool_kernel", "swiglustep", "_swiglustep_kernel",
        cann_symbols.Div, cann_symbols.Divs, cann_symbols.Tanh, cann_symbols.Sigmoid, cann_symbols.L2Normalize, cann_symbols.Clamp,
        "_hash_ids_kernel", "_q_gather_prep_head_major_kernel",
        "_pack_dcp_output_lse_kernel", "_pack_dcp_output_lse_batched_kernel",
        "_fused_dcp_lse_combine_kernel", "_fused_dcp_lse_combine_head_scatter_kernel",
        "precopy_mamba_align_fused_kernel", "_commit_kda_state_kernel", "_commit_kda_state_grouped_kernel",
        "_fused_eh_norm_kernel", "_indexer_quant_cache_int8_kernel",
        cann_symbols.NeTensor, cann_symbols.ArgMax, cann_symbols.InplaceIndexCopy,
        "_prepare_qsa_mask_words_kernel", "_copy_qsa_fia_output_kernel", cann_symbols.InplaceScatter,
    }) | _VECTOR_TRITON_IDS,
    VectorPhysicsKernel(),
    supports_periodic_waves=True,
    declared_feature_flags=frozenset({"add_rmsnorm_quant_fusion", "fp32_residual_norm_fusion",
                                      "unit_offset_rmsnorm_fusion"}) | TRITON_BUFFER_FEATURE_FLAGS,
    upstream_sources=("cann/ops-nn:norm", _NORM_QUANT_FUSION_PASS.relative_path),
)


CLAMPED_SWIGLU_KIND = "swiglu_clamped"
STEP5_SWIGLU_KIND = "swiglustep"
