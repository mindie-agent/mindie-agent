# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed MX matrix execution and physical traffic accounting.

[Role] Lower resolved operand layouts, owners and scale planes to a Cube schedule.
[Invariants] The tile grid, emitted transfers and resource bounds use the same cropped extents.
[Timeouts & Locks] Bounded in-memory arithmetic without locks.
[Side-Effect Policy] Return immutable stage descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import isfinite, prod
from typing import Final, Literal, Protocol, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import (
    DieMicroarchSpec,
    PostLoadWeightABI,
    PrimitiveId,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code, parse_weight_format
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
    ActiveCoreDoubleBufferSpec,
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
    ShippingTilingSpec,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_enums import (
    ActivationOp,
    DeviceArch,
    PhysicalLayout,
    ScalePacking,
    TransferPipe,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    MatrixWave,
    matrix_cold_read_startup_ns,
    matrix_copy_rate,
    matrix_critical_tile_area,
    matrix_fixpipe_terms,
    matrix_handoff_ms,
    matrix_load_cap,
    matrix_paired_aivs,
    matrix_panel_waves,
    matrix_split_k,
    matrix_strided_service,
    matrix_sum_work,
    matrix_wave,
)
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    RawDieL2Bytes,
    resolve_usable_l2_bytes,
)
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.physical_mechanisms import DAV_2201_PRESET, DAV_3510_PRESET

# CANN 9.3.0 TransQuantParamV2 (trans_quant_param_v2.h:129-233):
# Single-AIV (GetBlockIdx() > 0 returns) scalar loop executing
# scaleGm_.GetValue(gmIdx) -> CalQuantPreScaleValue(FP32->FP19 uint64) ->
# resTensor.SetValue(idx, quantPre) -> DataCopyPad UB->GM when QuantMatmulV5 /
# QuantBatchMatmulV3 receives unpacked FP32 per-channel integer weight scales.
# Floating-point quantized operands use the native Cube/Fixpipe scale path.
TRANS_QUANT_PARAM_V2_FP32_SCALE_DTYPES = frozenset({"fp32", "float32", "float"})
TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES = frozenset({DTypeCode.INT8, DTypeCode.INT4})
TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM = 38
TRANS_QUANT_PARAM_V2_INPUT_BYTES = 4
TRANS_QUANT_PARAM_V2_OUTPUT_BYTES = 8
_P11_PRIMITIVE_ID: PrimitiveId = "P11_simt"
_P11_SIMT_OPS_METRIC = "simt_ops_per_s_per_aiv"
_MS_PER_SECOND = 1e3


def _uses_arch35_matrix(hw: ResolvedHardwareEnv) -> bool:
    return hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")


def _positive(value: float) -> bool:
    return isfinite(value) and value > 0


def _prologue_latency_ms(count: int, simt_rate: float, clock_hz: float) -> float:
    execution_rate = simt_rate if _positive(simt_rate) else clock_hz
    if not _positive(execution_rate):
        raise ModelingError(f"trans_quant_param_v2_execution_rate_required:{_P11_PRIMITIVE_ID}.{_P11_SIMT_OPS_METRIC}")
    # Only the scalar conversion is serialized. Dispatch belongs to runtime
    # and the stage work vector already carries MTE3 and HBM service.
    return count * TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM / execution_rate * _MS_PER_SECOND


def _per_token(spec: MatrixKernelSpec, op: PhysicalKernelOp) -> bool:
    return bool(spec.activation_scale_format or spec.activation_scale_pack == "per_token"
                or _port(op.input_ports, _ACTIVATION_SCALES)
                or any(port.scale_bytes for port in op.input_ports if port.port_name in _ACTIVATION_PORTS))


def trans_quant_param_v2_leaf_stage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, aiv: tuple[int, ...], weight: TensorPortContract | None,
) -> LeafStageSpec | None:
    """Build the single-AIV conversion for an Arch35 per-channel FP32 scale port."""
    spec = op.spec
    if (spec.kind != "matrix" or spec.grouped.present or not _uses_arch35_matrix(hw)
            or spec.output_dtype != "fp16" or _per_token(spec, op)
            or op.abi_binding.aclnn_symbol not in {cann_symbols.QuantMatmulV5, cann_symbols.QuantBatchMatmulV3}
            or any(dtype not in TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES
                   for dtype in (spec.dtype_a, spec.dtype_b))):
        return None
    scale_format = spec.weight_scale_format or (weight.scale_dtype if weight else "") or (
        spec.mx_quant.value.weight_scale_dtype if spec.mx_quant.present else ""
    )
    if scale_format not in TRANS_QUANT_PARAM_V2_FP32_SCALE_DTYPES:
        return None
    if not hw.microarch.present or not aiv:
        raise ModelingError("trans_quant_param_v2_aiv_required")
    arch = hw.microarch.value
    count = prod(weight.scale_shape) if weight is not None and weight.scale_shape else spec.n
    if count <= 0:
        raise ModelingError("trans_quant_param_v2_scale_elements_required")
    latency_ms = _prologue_latency_ms(
        count, hw.primitive_band(_P11_PRIMITIVE_ID, _P11_SIMT_OPS_METRIC).value_or(0.0), arch.clock_hz,
    )
    out_bytes = count * TRANS_QUANT_PARAM_V2_OUTPUT_BYTES
    return LeafStageSpec(
        "trans_quant_param_v2",
        ResourceWorkTerms(mte3_bytes=out_bytes, hbm_read_bytes=count * TRANS_QUANT_PARAM_V2_INPUT_BYTES,
                          hbm_write_bytes=out_bytes),
        latency_ms=latency_ms,
        placement=(PipePlacement("mte3", aiv[:1]),),
    )


# Caller citations used when projecting source evidence.
_MX_WEIGHT_QUANTIZATION = SourceRef(
    "vllm-project/vllm-ascend", "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py",
    "f9d03f16ae93fb678da5ff0135848226b585960dc1abe45252719ce7eb29e65a",
)

SWIGLU_MX_AIV_UNITS: Final = 64
SWIGLU_MX_GROUP: Final = 32
SWIGLU_MX_STAGES: Final = ("load_gate_up", "swiglu_amax_ue8m0",
                          "store_payload_scale")
_MX_GROUP = 32
_MX_PAIR = 2 * _MX_GROUP
_NVFP4_GROUP = 16
_NVFP4_TENSOR_SCALE_BYTES = 4
_FP8_GROUP = 128
_FIXPIPE_N_ALIGN = 32
_FIXPIPE_UNALIGNED_SHARE = 0.25 / 0.80
_FIXPIPE_ATOMIC_ADD_DTYPES = frozenset({"fp32", "float32", "fp16", "float16", "bf16", "bfloat16"})
# Local L0C->UB per-K-group loop appends 3 tail stages: fixpipe, handoff_to_aiv, epilogue.
_MX_K_LOOP_TAIL_STAGES = 3
# 4-bit to 8-bit AIV unpack holds 1 packed input nibble + 2 unpacked output nibbles (1.5 B/elem) in UB.
_MX_UNPACK_UB_NIBBLES = 3
_QUANT_RING_BYTES = 50 * 1024 * 1024
_DEQUANT_OPS = 6
_MSD_RECONSTRUCT_OPS = 7
_SIMD_CAST_LANE_RATIO = 4.0
_DUAL_LEVEL_ABI = "DualLevelQuantMatmulWeightNz"
_DUAL_L0C_SLOTS = 3
_A5_L1_SLOTS = 4
_A5_L0C_SLOTS = 2
_ARCH35_TILE_SHAPES = (16, 32, 64, 128, 256)
_ARCH35_TILE_WIDTHS = (*_ARCH35_TILE_SHAPES, 512)
_SWIZZLE_M, _SWIZZLE_N = 4, 8
_FRACTAL_NZ_M_ALIGN = 16
_FRACTAL_NZ_C0_BITS = 256
_DEFAULT_TILE_MN = 128
# CATLASS examples/53_ascend950_fp8_mx_matmul/fp8_mx_matmul_aswt.cpp:165-179
# and examples/54_ascend950_fp4_mx_matmul/fp4_mx_matmul_aswt.cpp use 256-wide blocks.
_MX_WIDE_TILE = 256
_MX_L1_SLOTS = 2
# Arch35 wqbmm/weight_quant_tool.h:66, weight_quant_cube_compute.h:319-357.
# A scale window spans several independent payload panels on MTE2.
_MX_SCALE_L1_K = 4096
_MX_MTE1_BYTES_PER_CYCLE = 256
_L0C_ELEMENT_BYTES = 4
_QUANT_MATMUL_L2_BUDGET_FRACTION = 100 / 192
_INT8_L2_IMPLEMENTATIONS = frozenset({
    cann_symbols.QuantMatmulV4, cann_symbols.QuantMatmulV5, cann_symbols.QuantBatchMatmulV3,
})
_FLOPS_PER_TFLOP = 1e12
_NS_PER_MS = 1e6
_NATIVE_MX_IMPLS = frozenset({"mxfp4_gemm", "mxfp8_gemm", "deepgemm_mx4", "deepgemm_mx8", "deepgemm_mx8w4"})

_BITS = {
    "int4": 4,
    "int4_pack": 4,
    "mxfp4": 4,
    "fp4_e2m1": 4,
    "int8": 8,
    "w8a8": 8,
    "w4a8": 8,
    "fp8": 8,
    "mxfp8": 8,
    "fp8_e4m3": 8,
    "fp8_e4m3fn": 8,
    "fp8_e5m2": 8,
    "hifloat8": 8,
    "bf16": 16,
    "fp16": 16,
    "fp32": 32,
    "hf32": 32,
    "int32": 32,
}
_PRECISION: dict[str, ComputePrecision] = {
    "bf16": "bf16",
    "fp16": "fp16",
    "int8": "int8",
    "int4": "int4",
    "w8a8": "int8",
    "w4a8": "int8",
    "int4_pack": "int4",
    "fp8": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e4m3fn": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "hifloat8": "hifloat8",
    "mxfp8": "mxfp8",
    "mxfp4": "mxfp4",
    "fp4_e2m1": "fp4_e2m1",
    "fp32": "fp32",
    "hf32": "hf32",
}
_QUANTIZER_INPUT_PRECISION: dict[str, Literal["bf16", "fp16"]] = {"bf16": "bf16", "fp16": "fp16"}
_SCALE_BYTES = {
    "fp16": 2, "bf16": 2, "fp32": 4, "int64": 8,
    "e8m0": 1, "ue8m0": 1, "fp8_e8m0": 1, "fp8_e4m3": 1, "fp8_e4m3fn": 1,
}
_E8M0 = frozenset({"e8m0", "ue8m0", "fp8_e8m0"})
_NVFP4 = frozenset({"nvfp4", "nvfp4_g16"})
_MX_DTYPES = {"mxfp4", "fp4_e2m1", "mxfp8"}
_NZ = {"NZ", "FRACTAL_NZ", "FRACTAL_NZ_C0_32"}
_ACTIVATION_OPS = {"none": 0, "silu": 5, "swiglu": 6, "situ": 6, "gelu": 9, "geglu": 10}
_ACTIVATION_PORTS = frozenset({"a", "x", "x1", "activation", "input", "input_tensor", "payload"})
_WEIGHT_PORTS = frozenset({"b", "x2", "weight", "weights"})
_ACTIVATION_SCALES = frozenset({"activation_scale", "activation_scales", "pertoken_scale", "x1_scale",
                                "scale_a", "per_token_scale"})
_WEIGHT_SCALES = frozenset({"weight_scale", "weight_scales", "scale", "x2_scale", "scale_b"})
_WEIGHT_OFFSETS = frozenset({"offset", "weight_offset", "antiquant_offset"})
_OUTPUT_PORTS = frozenset({"output", "out", "y", "activation", "tensor", "payload"})
_OUTPUT_SCALES = frozenset({"scale", "scales", "mxscale", "activation_scales"})
_DEFERRED_PRIMITIVES = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")


def _ceil(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _align(value: int, unit: int) -> int:
    return _ceil(value, unit) * unit


def _group_rows(spec: MatrixKernelSpec) -> tuple[int, ...]:
    if not spec.grouped.present:
        return (spec.m,) * spec.batch_groups
    group = spec.grouped.value
    if group.group_rows:
        return group.group_rows
    if group.group_list_type == "count":
        return group.group_list
    if group.group_list_type == "cumsum" and group.group_list:
        return tuple(
            end - start
            for start, end in zip((0, *group.group_list[:-1]), group.group_list, strict=True)
        )
    if group.routing.present:
        return group.routing.value.per_expert_token_counts
    if spec.m:
        raise ValueError("mx_matrix_group_rows_required")
    return ()


def _port(
    ports: tuple[TensorPortContract, ...], names: frozenset[str]
) -> TensorPortContract | None:
    return next((port for port in ports if port.port_name.casefold() in names), None)


def _operand_port(port: TensorPortContract | None) -> Slot[PortName]:
    return Slot.of(PortName(port.port_name)) if port is not None else EMPTY_SLOT


def _operand(
    dtype: str, layout: str, mx: bool, group_size: int, scale_bytes: int, *, nvfp4: bool
) -> PostLoadWeightABI:
    nz = layout in _NZ
    weight_fmt = parse_weight_format(dtype)
    return PostLoadWeightABI(
        "matrix_operand",
        weight_fmt,
        weight_fmt,
        "FRACTAL_NZ" if nz else "ND",
        nz_m_align=_FRACTAL_NZ_M_ALIGN if nz else 1,
        nz_k_align=_FRACTAL_NZ_C0_BITS // _BITS[dtype] if nz else 1,
        aux_bytes_per_out_channel=scale_bytes if not (mx or nvfp4 or group_size) else 0,
        aux_bytes_fixed_per_tensor=_NVFP4_TENSOR_SCALE_BYTES if nvfp4 else 0,
        scale_group_size=_NVFP4_GROUP if nvfp4 else _MX_GROUP if mx else group_size,
        scale_elem_bytes=1 if mx or nvfp4 else scale_bytes,
        scale_pair_padded=mx and not nvfp4,
    )


def _matrix_bytes(abi: PostLoadWeightABI, rows: int, k: int) -> tuple[int, int]:
    if not rows:
        return 0, 0
    payload, padding, scales = abi.physical_matrix_bytes(rows, k, _BITS[abi.resident_format])
    if abi.storage_format == PhysicalLayout.ND.value and _BITS[abi.resident_format] == 4:
        # Packed-x2 storage cannot share the tail byte of two adjacent rows.
        payload = rows * _ceil(k, 2)
    return payload + padding, scales


@dataclass(frozen=True, slots=True)
class _Panels:
    requests: int
    misses: int
    scales: int
    scale_misses: int = 0

    def gm_reads(self, payload_ub: bool, scale_ub: bool) -> _Panels:
        """Each explicitly bound plane has its own residency."""
        payload = 0 if payload_ub else self.requests - self.scales
        cold = 0 if payload_ub else self.misses - self.scale_misses
        scales = 0 if scale_ub else self.scales
        scale_misses = 0 if scale_ub else self.scale_misses
        return _Panels(payload + scales, cold + scale_misses, scales, scale_misses)


def _panels(
    abi: PostLoadWeightABI, rows: int, k: int, tile: int, partners: int, unique: int
) -> _Panels:
    full, tail = divmod(rows, tile)
    payload, scales = _matrix_bytes(abi, tile, k)
    tail_payload, tail_scales = _matrix_bytes(abi, tail, k)
    # Group scales are tiled by rows. A level-two scale belongs to the entire shard.
    all_scales = (
        full * scales + tail_scales
        - (full + bool(tail) - 1) * abi.aux_bytes_fixed_per_tensor
    )
    size = full * payload + tail_payload + all_scales
    return _Panels(size * partners, size * unique, all_scales * partners, all_scales * unique)


def _output(
    spec: MatrixKernelSpec,
    mx: MxQuantEpilogueParams,
    op: PhysicalKernelOp,
    rows: int,
    width: int,
) -> tuple[int, tuple[TensorPortContract, ...], Slot[PortName]]:
    dtype = mx.epilogue_quant_dtype or spec.output_dtype
    output = _port(op.output_ports, _OUTPUT_PORTS)
    if output is None and len(op.output_ports) == 1:
        (output,) = op.output_ports
    payload = _ceil(rows * width * _BITS[dtype], 8)
    scale_shape = (rows, _ceil(width, _MX_PAIR), 2) if dtype in _MX_DTYPES else ()
    scale_bytes = rows * 2 * _ceil(width, _MX_PAIR) if scale_shape else 0
    if output is not None:
        physical = output.physical_bytes + max(output.scale_bytes, scale_bytes)
        return physical, op.output_ports, _operand_port(output)
    if op.output_ports:
        raise ValueError("mx_matrix_output_port_missing")
    plane = "e8m0_block1x32" if scale_shape else mx.epilogue_scale_plane
    return payload + scale_bytes, (
        TensorPortContract(
            "output",
            "ND",
            parse_dtype_code(dtype),
            (rows, width),
            (rows, width),
            payload,
            payload,
            ScalePlane(
                plane, DTypeCode.FP8_E8M0 if scale_shape else "", "",
                scale_shape, scale_bytes, _MX_GROUP if scale_shape else 0,
            ),
            quant_already_materialized=bool(mx.epilogue_quant_dtype),
        ),
    ), EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _OperandTraffic:
    left: _Panels
    right: _Panels
    tile_count: int
    working_set: int


def _native_tiles(
    spec: MatrixKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, rows: int,
    a_abi: PostLoadWeightABI, b_abi: PostLoadWeightABI, precision: ComputePrecision, owners: int,
    *, activation_copy_rate: float | None, dual_level: bool,
) -> tuple[int, int]:
    """Choose among native block widths using Cube waves and operand supply."""
    m = max(rows, spec.padded_m)
    a_bytes = sum(_matrix_bytes(a_abi, m, spec.k))
    b_bytes = sum(_matrix_bytes(b_abi, spec.n, spec.k))
    cube_rate = hw.native_cube_peak_tflops(precision) * _FLOPS_PER_TFLOP / arch.aic_count
    supply_rate = activation_copy_rate or arch.chip_pipe_rate("mte2_aic")

    def cost(shape: tuple[int, int]) -> tuple[float, float]:
        tm, tn = shape
        ma, nb = _ceil(m, tm), _ceil(spec.n, tn)
        cube = 2 * matrix_critical_tile_area(m, spec.n, tm, tn, owners) * spec.k / cube_rate
        # Full tiles execute on the busiest lane until the final wave drains.
        # A short last M or N strip cannot inflate the full-tile byte count.
        waves = _ceil(ma * nb, owners)
        left = waves * a_bytes * min(tm, m) / m * arch.aic_count / supply_rate
        right = waves * b_bytes * min(tn, spec.n) / spec.n * arch.aic_count / supply_rate
        supply = left + right
        if activation_copy_rate is not None and not spec.l2_weight_cache_disable:
            supply = max(supply, b_bytes * (ma - 1) / hw.l2_service_bytes_per_s)
        return max(cube, supply), supply

    l0c_slots = _DUAL_L0C_SLOTS if dual_level else _A5_L0C_SLOTS if _uses_arch35_matrix(hw) else 1
    fp4_k_outer_b = (_BITS[a_abi.resident_format] == 4 or _BITS[b_abi.resident_format] == 4) and not spec.transpose_b
    min_tn = (
        (_MX_PAIR if fp4_k_outer_b else _FIXPIPE_N_ALIGN)
        if _uses_arch35_matrix(hw) else _FRACTAL_NZ_M_ALIGN
    )
    max_tn = max(_FRACTAL_NZ_M_ALIGN, _align(spec.n, _FRACTAL_NZ_M_ALIGN))
    tn_floor = min(min_tn, max_tn)
    # Use the wide-N MX template for paired ND operands. Reserve the
    # double-buffered L0C height for a full block before cropping a tail.
    # Widths narrower than the base MN block would split the scale strip.
    paired_nd = (a_abi.scale_pair_padded and b_abi.scale_pair_padded
                 and b_abi.storage_format == PhysicalLayout.ND.value and spec.transpose_b)
    heights = tuple(tm for tm in _ARCH35_TILE_SHAPES if tm == _FRACTAL_NZ_M_ALIGN or tm // 2 < m)
    if paired_nd and _DEFAULT_TILE_MN ** 2 * _L0C_ELEMENT_BYTES * l0c_slots <= arch.l0c_bytes:
        tn_floor = min(max_tn, _DEFAULT_TILE_MN)
        heights = (_DEFAULT_TILE_MN,)
    # The N floor constrains the hardware template, not its last live
    # strip. When no power of two lies in the interval (e.g. 48..48),
    # admit the smallest covering template. Keep wider choices out of
    # the search when an in-range template already fits.
    widths = tuple(tn for tn in _ARCH35_TILE_WIDTHS if tn >= tn_floor)
    candidates = (
        (tm, tn) for tm in heights for tn in widths
        if (tn <= max_tn or tn == widths[0])
        and tm * tn * _L0C_ELEMENT_BYTES * l0c_slots <= arch.l0c_bytes
    )
    best = min(candidates, key=cost, default=None)
    if best is None:
        raise ModelingError("mx_matrix_no_native_tile_fits_l0c")
    return best


def _quant_matmul_l2_tiles(
    spec: MatrixKernelSpec, physical_rows: int, tile_m: int, tile_n: int,
    a_abi: PostLoadWeightABI, b_abi: PostLoadWeightABI, capacity: int, owners: int,
) -> tuple[int, int, int]:
    """Fit an M/N region with both INT8 inputs and its output in L2."""
    m_tiles, n_tiles = _ceil(physical_rows, tile_m), _ceil(spec.n, tile_n)
    left = sum(_matrix_bytes(a_abi, physical_rows, spec.k))
    right = sum(_matrix_bytes(b_abi, spec.n, spec.k))
    left_tile = sum(_matrix_bytes(a_abi, tile_m, spec.k))
    output_bits = _BITS[spec.output_dtype]
    keep_left = spec.l2_weight_cache_disable and left <= capacity
    best = (0, left * n_tiles + right * m_tiles)
    regions = (n_tiles, m_tiles, 0)
    for n_span in range(1, n_tiles + 1):
        width = min(spec.n, n_span * tile_n)
        right_region = 0 if spec.l2_weight_cache_disable else sum(_matrix_bytes(b_abi, width, spec.k))
        out_tile = _ceil(tile_m * width * output_bits, 8)
        m_span = min(m_tiles, (capacity - right_region) // (left_tile + out_tile))
        if m_span < 1:
            break
        n_regions, m_regions = _ceil(n_tiles, n_span), _ceil(m_tiles, m_span)
        if spec.l2_weight_cache_disable:
            m_regions = m_tiles
        a_unique = 1 if keep_left else n_regions
        key = (-min(owners, m_span * n_span), left * a_unique + right * m_regions)
        if key < best:
            best = key
            regions = a_unique, m_regions, right_region + m_span * (left_tile + out_tile)
    return regions


@runtime_checkable
class _AdmissionMemoryCarrier(Protocol):
    @property
    def admission_memory_view(self) -> AdmissionMemoryView | None: ...


def _operand_traffic(
    spec: MatrixKernelSpec, arch: DieMicroarchSpec, rows: tuple[int, ...],
    a_abi: PostLoadWeightABI, b_abi: PostLoadWeightABI, deepgemm: bool, die: int,
    admission_memory_view: AdmissionMemoryView | None,
    *, native_tiles: tuple[int, int] | None = None, int8_l2_owners: int = 0,
) -> _OperandTraffic:
    group = spec.grouped.value if spec.grouped.present else None
    default_m, default_n = native_tiles or (_DEFAULT_TILE_MN, _DEFAULT_TILE_MN)
    tile_m = _align(spec.tile_m or (group.base_m if group else 0) or default_m, 16)
    tile_n = _align(spec.tile_n or (group.base_n if group else 0) or default_n, 16)
    # With one M strip, each B panel serves one output tile. It still
    # pipelines through L1, but does not need persistent L2 weight residency.
    stream_weights = max(rows) <= tile_m
    n_tiles = _ceil(spec.n, tile_n)
    max_a, max_b = (
        sum(_matrix_bytes(abi, extent, spec.k))
        for abi, extent in (
            (a_abi, min(tile_m, max(rows))),
            (b_abi, min(tile_n, spec.n)),
        )
    )
    swizzle_m, swizzle_n = (
        (_SWIZZLE_M, _SWIZZLE_N)
        if deepgemm or arch.has_l0c_to_ub
        else (1, 1)
    )
    window_set = (
        min(swizzle_m, _ceil(max(rows), tile_m)) * max_a
        + (0 if stream_weights or spec.l2_weight_cache_disable else min(swizzle_n, n_tiles) * max_b)
    )
    capacity = resolve_usable_l2_bytes(
        Slot.of(admission_memory_view) if admission_memory_view is not None else EMPTY_SLOT, die, fallback_raw_l2=RawDieL2Bytes(int(arch.l2_bytes * arch.l2_effective_fraction)),
    )
    reuse = window_set <= capacity
    output_bits = _BITS[spec.output_dtype]
    working_set = 0
    a_requests = b_requests = a_misses = b_misses = a_scales = b_scales = m_tiles = 0
    a_scale_misses = b_scale_misses = 0
    for row in rows:
        if not row:
            continue
        physical_rows = row if group or a_abi.storage_format == "ND" else max(row, spec.padded_m)
        m_count = _ceil(physical_rows, tile_m)
        m_tiles += m_count
        a_total = sum(_matrix_bytes(a_abi, physical_rows, spec.k))
        b_total = sum(_matrix_bytes(b_abi, spec.n, spec.k))
        a_unique = _ceil(n_tiles, swizzle_n) if reuse else n_tiles
        b_unique = _ceil(m_count, swizzle_m) if reuse else m_count
        if int8_l2_owners:
            # QuantBatchMatmulV3BasicTiling::CalcTile includes C in the
            # working set and preserves a full grid before minimizing reloads.
            l2_budget = min(capacity, int(arch.l2_bytes * _QUANT_MATMUL_L2_BUDGET_FRACTION))
            a_unique, b_unique, working_set = _quant_matmul_l2_tiles(
                spec, physical_rows, tile_m, tile_n, a_abi, b_abi, l2_budget, int8_l2_owners,
            )
        else:
            working_set += a_total + (0 if stream_weights or spec.l2_weight_cache_disable else b_total)
            if stream_weights:
                a_unique = 1 if a_total <= capacity else n_tiles
                b_unique = 1
            elif reuse:
                if spec.l2_weight_cache_disable:
                    a_unique = 1 if a_total <= capacity else _ceil(n_tiles, swizzle_n)
                    b_unique = m_count
                else:
                    # Compare M-window and N-window ASWT sweeps under physical L2 capacity.
                    live_a = sum(_matrix_bytes(a_abi, min(physical_rows, swizzle_m * tile_m), spec.k))
                    live_b = sum(_matrix_bytes(b_abi, min(spec.n, swizzle_n * tile_n), spec.k))
                    out_m = _ceil(min(physical_rows, swizzle_m * tile_m) * spec.n * output_bits, 8)
                    out_n = _ceil(physical_rows * min(spec.n, swizzle_n * tile_n) * output_bits, 8)
                    m_a = 1 if live_a + max_b <= capacity else _ceil(n_tiles, swizzle_n)
                    m_b = 1 if live_a + b_total + out_m <= capacity else _ceil(m_count, swizzle_m)
                    n_b = 1 if max_a + live_b <= capacity else _ceil(m_count, swizzle_m)
                    n_a = 1 if a_total + live_b + out_n <= capacity else _ceil(n_tiles, swizzle_n)
                    if m_a * a_total + m_b * b_total <= n_a * a_total + n_b * b_total:
                        a_unique, b_unique = m_a, m_b
                    else:
                        a_unique, b_unique = n_a, n_b
        left = _panels(
            a_abi,
            physical_rows,
            spec.k,
            tile_m,
            n_tiles,
            a_unique,
        )
        right = _panels(
            b_abi,
            spec.n,
            spec.k,
            tile_n,
            m_count,
            m_count if spec.l2_weight_cache_disable or stream_weights else b_unique,
        )
        a_requests += left.requests
        a_misses += left.misses
        b_requests += right.requests
        b_misses += right.misses
        a_scales += left.scales
        b_scales += right.scales
        a_scale_misses += left.scale_misses
        b_scale_misses += right.scale_misses
    return _OperandTraffic(
        _Panels(a_requests, a_misses, a_scales, a_scale_misses),
        _Panels(b_requests, b_misses, b_scales, b_scale_misses),
        m_tiles * n_tiles, working_set,
    )


def _read_access(
    rank: int, sector: int, burst: int, panel: _Panels, copy: PipeName, bypass: bool,
    *, operand_port: Slot[PortName],
) -> DirectionalHbmAccess:
    aligned = _align(panel.requests, sector)
    misses = _align(panel.misses, sector)
    return DirectionalHbmAccess(rank, "read", panel.requests, aligned, aligned - misses,
                                misses, sector, _align(panel.misses, burst), copy, bypass,
                                operand_port=operand_port)


def _panel_reads(
    rank: int, sector: int, burst: int, panel: _Panels, copy: PipeName, bypass: bool,
    payload_port: TensorPortContract | None, scale_port: TensorPortContract | None, *,
    packed_scale: bool = False, scale_name: str, scale_copy: PipeName = "mte2_aic",
) -> tuple[DirectionalHbmAccess, ...]:
    if not panel.requests:
        return ()
    if panel.scales:
        scales = _Panels(panel.scales, panel.scale_misses, 0)
        scale_name = scale_port.port_name if scale_port is not None and not packed_scale else scale_name
        scale = _read_access(rank, sector, burst, scales, scale_copy, bypass, operand_port=Slot.of(PortName(scale_name)))
        if panel.requests == panel.scales:
            return (scale,)
        payload = _Panels(panel.requests - panel.scales, panel.misses - panel.scale_misses, 0)
        data = _read_access(rank, sector, burst, payload, copy, bypass, operand_port=_operand_port(payload_port))
        return (
            data, scale,
        )
    return (_read_access(rank, sector, burst, panel, copy, bypass, operand_port=_operand_port(payload_port)),)


@dataclass(frozen=True, slots=True)
class _Path:
    """Operand representation on the Cube and the number of separate L0C publications."""

    msd: bool
    expand_both: bool
    widen_b: bool
    dequant: bool
    dual_level: bool
    k_groups: int
    local: bool

    @classmethod
    def from_spec(cls, spec: MatrixKernelSpec, op: PhysicalKernelOp, arch: DieMicroarchSpec,
                  a: PostLoadWeightABI, b: PostLoadWeightABI, mx: MxQuantEpilogueParams) -> _Path:
        local = arch.has_l0c_to_ub
        integer = spec.dtype_a in {"int4", "int8"} and spec.dtype_b in {"int4", "int8"}
        msd = not local and integer and spec.dtype_a == "int8" and spec.dtype_b == "int4"
        expand_both = local and spec.dtype_a == spec.dtype_b == "int4"
        widen_b = not (msd or expand_both) and (
            mx.dequant_before_compute or (_BITS[b.resident_format] == 4 and _BITS[a.resident_format] == 8)
        )
        # E8M0 operands are native MX. Block FP8 instead publishes a separate
        # accumulator at each K-group so that the two scales can be applied.
        block_fp8 = (local and spec.dtype_a in {"fp8_e4m3", "fp8_e5m2", "fp8_e4m3fn"}
                     and not (a.scale_pair_padded or b.scale_pair_padded)
                     and (a.scale_group_size == _FP8_GROUP or b.scale_group_size == _FP8_GROUP))
        dual = op.abi_binding.abi_id == _DUAL_LEVEL_ABI
        group = mx.weight_scale_group_size if dual else _FP8_GROUP
        if dual and (not local or group <= 0):
            raise ModelingError("dual_level_quant_outer_group_required")
        k_groups = _ceil(spec.k, group) if (dual or block_fp8) else 1
        dequant = (
            (integer and spec.output_dtype != "int32" and (_per_token(spec, op) or spec.output_dtype == "bf16"))
            or msd or block_fp8 or dual or (spec.batch_groups > 1 and spec.dtype_a in {"fp8_e4m3", "fp8_e5m2"}
                                           and not (a.scale_pair_padded or b.scale_pair_padded))
        )
        return cls(msd, expand_both, widen_b, dequant, dual, k_groups, local)


def _stage_transfer(
    rank: int, size: int, burst: int, direction: Literal["read", "write"], pipe: PipeName,
    *, port: Slot[PortName] = EMPTY_SLOT,
) -> DirectionalHbmAccess:
    aligned = _align(size, burst)
    return DirectionalHbmAccess(rank, direction, size, aligned, 0, aligned, burst, aligned, pipe, operand_port=port)


def _cast_vector_ops(size_bytes: int, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec) -> float:
    """Express 256B/cyc P09 SIMD cast demand in vector-pipe equivalent ops."""
    peaks = dict(hw.vector_peaks_tflops)
    vector_peak = peaks["vector"]
    fp32_peak = peaks.get("fp32") or vector_peak
    overlay = dict(hw.rate_overlay.value.rates) if hw.rate_overlay.present else {}
    vector_chip_rate = overlay.get("vector") or arch.chip_pipe_rate("vector") or (vector_peak * _FLOPS_PER_TFLOP)
    alu_per_aiv = vector_chip_rate / arch.aiv_count
    cast_band = hw.primitive_band("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv")
    cast_per_aiv = cast_band.value if cast_band.found and cast_band.value > 0 else _SIMD_CAST_LANE_RATIO * alu_per_aiv
    return size_bytes * (alu_per_aiv / cast_per_aiv) * (fp32_peak / vector_peak)


def _unpack(
    path: _Path, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, rank: int,
    aic: tuple[int, ...], aiv: tuple[int, ...], left: int, right: int, waves: int, scale_bytes: int,
) -> tuple[tuple[LeafStageSpec, ...], int]:
    if not (path.msd or path.expand_both or path.widen_b):
        return (), 0
    # A3 MSD splits each INT8 activation into two INT4 operands. The two
    # packed rows occupy the original payload size. A5 lacks INT4 Cube.
    if path.msd:
        size = left
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("int8", 2 * left),))
    elif path.expand_both:
        size = 2 * (left + right)
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("int8", size),))
    else:
        size = right * 2
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", _cast_vector_ops(size, hw, arch)),))
    vector = LeafStageSpec("unpack_operands", vector_work, placement=(PipePlacement("aiv", aiv),))
    if path.widen_b and arch.has_ub_to_l1:
        # TransMxScaleNdToDnVf gathers one B16 lane per pair of E8M0
        # values. Use the B16 vector pipe separately from the A8W4 cast.
        scales = (LeafStageSpec(
            "transpose_weight_scales", ResourceWorkTerms(aiv_ops_by_dtype=(("fp16", scale_bytes // 2),)),
            placement=(PipePlacement("aiv", aiv),),
        ),) if scale_bytes else ()
        to_l1 = LeafStageSpec(
            "weight_to_l1", ResourceWorkTerms(extended=(PipeWorkTerm("mte3_ub_l1", size + scale_bytes, "bytes"),)),
            latency_ms=waves * matrix_handoff_ms(hw, local=True), placement=(PipePlacement("mte3_ub_l1", aiv),),
        )
        return (vector, *scales, to_l1), 0
    burst = arch.hbm_burst_granule_bytes
    write = _stage_transfer(rank, size, burst, "write", "mte3")
    read = _stage_transfer(rank, size, burst, "read", "mte2_aic")
    return (vector, LeafStageSpec(
        "unpack_to_gm", hbm_accesses=(write,), placement=(PipePlacement("mte3", aiv),),
        latency_ms=waves * matrix_handoff_ms(hw, local=False),
    ), LeafStageSpec(
        "reload_unpacked", hbm_accesses=(read,), placement=(PipePlacement("mte2_aic", aic),),
    )), size


def _scale_stage_spec(stage: LeafStageSpec, mult: int, suffix: str) -> LeafStageSpec:
    """Scale a K-group stage across ``mult`` steady-state iterations without losing traffic."""
    work = stage.work
    return replace(
        stage,
        stage_id=f"{stage.stage_id}{suffix}",
        work=ResourceWorkTerms(
            aic_flops=tuple((dtype, amount * mult) for dtype, amount in work.aic_flops),
            aiv_ops=work.aiv_ops * mult,
            aiv_ops_by_dtype=tuple((dtype, amount * mult) for dtype, amount in work.aiv_ops_by_dtype),
            mte1_bytes=work.mte1_bytes * mult,
            mte2_aic_bytes=work.mte2_aic_bytes * mult,
            mte2_aiv_bytes=work.mte2_aiv_bytes * mult,
            mte3_bytes=work.mte3_bytes * mult,
            fixpipe_bytes=work.fixpipe_bytes * mult,
            hbm_read_bytes=work.hbm_read_bytes * mult,
            hbm_write_bytes=work.hbm_write_bytes * mult,
            l2_bytes=work.l2_bytes * mult,
            hccl_bytes=work.hccl_bytes * mult,
            aicpu_ms=work.aicpu_ms * mult,
            extended=tuple(replace(term, amount=term.amount * mult) for term in work.extended),
        ),
        latency_ms=stage.latency_ms * mult,
        deliveries=tuple(replace(term, amount=term.amount * mult) for term in stage.deliveries),
        hbm_accesses=tuple(
            replace(
                access,
                logical_bytes=access.logical_bytes * mult,
                aligned_bytes=access.aligned_bytes * mult,
                hit_bytes=access.hit_bytes * mult,
                miss_bytes=access.miss_bytes * mult,
                dram_service_bytes=access.dram_service_bytes * mult,
            )
            for access in stage.hbm_accesses
        ),
    )


def _fold_k_loop_waves(waves: tuple[TileWaveSpec, ...]) -> tuple[TileWaveSpec, ...]:
    """Fold repeated K-group pipelines into prologue (1) + parallel steady (N-2) + tail (1).

    Preserves the 2-phase ``(k_ping_pong, k_tail)`` contract and ``slots_depth``, while keeping
    per-core ``stage_runs <= 24``, exact resource conservation, and tandem pipeline timing.
    """
    folded: list[TileWaveSpec] = []
    for wave in waves:
        if len(wave.phases) != 2 or wave.phases[0].repeat_count <= 1:
            folded.append(wave)
            continue
        ping_pong, k_tail = wave.phases
        steady_reps = ping_pong.repeat_count - 1
        prologue = ping_pong.stages
        steady = tuple(_scale_stage_spec(stage, steady_reps, "_steady") for stage in prologue)
        prologue_edges = tuple(edge for edge in ping_pong.sync_edges if edge.iteration_lag == 0)
        steady_edges = tuple(SyncEdge(stage.stage_id, f"{stage.stage_id}_steady", "data") for stage in prologue)
        folded_ping = WavePhaseSpec(
            ping_pong.phase_id,
            (*prologue, *steady),
            (*prologue_edges, *steady_edges),
            repeat_count=1,
        )
        tail_edges = tuple(edge for edge in k_tail.sync_edges if edge.iteration_lag == 0) + tuple(
            SyncEdge(f"{stage.stage_id}_steady", stage.stage_id, "loop_lag", 1) for stage in prologue
        )
        folded_tail = WavePhaseSpec(k_tail.phase_id, k_tail.stages, tail_edges, repeat_count=1)
        folded.append(replace(wave, phases=(folded_ping, folded_tail)))
    return tuple(folded)


def _publish(
    path: _Path, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, rank: int, spec: MatrixKernelSpec,
    aic: tuple[int, ...], aiv: tuple[int, ...], elements: int, issued_elements: int, owner_waves: int,
    output: int, output_port: Slot[PortName], *, tile_n: int, write: bool, vector_ops: int,
    splits: int = 1, atomic_split_k: bool = False, output_balance: float = 1.0,
) -> tuple[tuple[LeafStageSpec, ...], int, int]:
    burst = arch.hbm_burst_granule_bytes
    if atomic_split_k:
        # Pure Cube Split-K (ops-nn QuantMmBatchMX / QuantMmBatchCube with isAtomicAdd)
        # accumulates directly into GM via AIC Fixpipe atomic add with zero AIV stages.
        store_logical = output * splits
        store_aligned = _align(output, burst) * splits
        publication = (
            (DirectionalHbmAccess(
                rank, "write", store_logical, store_aligned, 0, store_aligned, burst, store_aligned,
                "fixpipe", operand_port=output_port,
            ),)
            if write else ()
        )
        cap, setup_ms = matrix_fixpipe_terms(
            hw, arch, len(aic),
            in_bytes=issued_elements * _L0C_ELEMENT_BYTES * path.k_groups * splits,
            out_bytes=store_aligned if publication else store_logical,
        )
        cap = replace(cap, max_rate=cap.max_rate * output_balance)
        if path.local and (spec.n % _FIXPIPE_N_ALIGN or tile_n % _FIXPIPE_N_ALIGN):
            cap = replace(cap, max_rate=cap.max_rate * _FIXPIPE_UNALIGNED_SHARE)
        write_caps: tuple[PipeCapTerm, ...] = (cap,)
        if publication:
            nominal_write = arch.hbm_write_gbps * 1e9
            write_rate = min(
                nominal_write,
                hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(nominal_write),
            )
            atomic_band = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s")
            if atomic_band.found and atomic_band.value > 0:
                write_rate = min(write_rate, atomic_band.value)
            write_caps = (PipeCapTerm("hbm_w", write_rate / _MS_PER_SECOND, rate_scope="chip_total"), cap)
        aic_sync = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns")
        if not aic_sync.found:
            aic_sync = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
        sync_ms = aic_sync.value_or(0.0) / _NS_PER_MS
        publications = owner_waves * path.k_groups
        atomic_stages = (
            LeafStageSpec("split_k_barrier", latency_ms=sync_ms, keep_empty=True, stage_role=StageRole.SYNC),
            LeafStageSpec(
                "fixpipe", ResourceWorkTerms(fixpipe_bytes=0.0 if publication else float(store_logical)),
                caps=write_caps, placement=(PipePlacement("fixpipe", aic),),
                latency_ms=setup_ms * publications, hbm_accesses=publication,
                stage_role=StageRole.RESULT_STORE,
            ),
        )
        return atomic_stages, 0, 0
    mix_split_k = splits > 1
    mix = path.dequant or bool(vector_ops) or mix_split_k
    width = _L0C_ELEMENT_BYTES if mix else _BITS[spec.output_dtype] // 8
    # MSD produces two FP16 partials per output before vector reconstruction.
    fix = elements * width * path.k_groups * splits if mix else output
    gm = mix and (not path.local or mix_split_k)
    local_passthrough = path.local and mix and not gm
    publication = (
        (_stage_transfer(rank, fix, burst, "write", "fixpipe", port=EMPTY_SLOT if gm else output_port),)
        if gm or (write and not mix) else ()
    )
    cap, setup_ms = matrix_fixpipe_terms(
        hw, arch, len(aic), in_bytes=issued_elements * _L0C_ELEMENT_BYTES * path.k_groups * splits,
        out_bytes=publication[0].aligned_bytes if publication else fix,
        local=local_passthrough,
    )
    cap = replace(cap, max_rate=cap.max_rate * output_balance)
    if path.local and (spec.n % _FIXPIPE_N_ALIGN or tile_n % _FIXPIPE_N_ALIGN):
        cap = replace(cap, max_rate=cap.max_rate * _FIXPIPE_UNALIGNED_SHARE)
    stage_fix_bytes: float = 0.0
    if not publication:
        stage_fix_bytes = float(fix)
        if local_passthrough:
            overlay = dict(hw.rate_overlay.value.rates) if hw.rate_overlay.present else {}
            res_bps = overlay.get("fixpipe") or arch.chip_pipe_rate("fixpipe")
            engine_rate_ms = res_bps * len(aic) / (arch.aic_count * _MS_PER_SECOND)
            if cap.max_rate > engine_rate_ms > 0:
                stage_fix_bytes = fix * (engine_rate_ms / cap.max_rate)
    publications = owner_waves * path.k_groups
    stages: tuple[LeafStageSpec, ...] = (LeafStageSpec(
        "fixpipe", ResourceWorkTerms(fixpipe_bytes=stage_fix_bytes), caps=(cap,),
        placement=(PipePlacement("fixpipe", aic),), latency_ms=setup_ms * publications,
        hbm_accesses=publication, stage_role=StageRole.WORK if mix else StageRole.RESULT_STORE,
    ),)
    if not mix:
        return stages, 0, 0
    sync_ms = (
        hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / _NS_PER_MS
        if mix_split_k else publications * matrix_handoff_ms(hw, local=path.local)
    )
    stages += (LeafStageSpec(
        "split_k_barrier" if mix_split_k else "handoff_to_aiv", latency_ms=sync_ms,
        stage_role=StageRole.SYNC, keep_empty=True,
    ),)
    if gm:
        stages += (LeafStageSpec(
            "reload_partials", placement=(PipePlacement("mte2_aiv", aiv),),
            hbm_accesses=(_stage_transfer(rank, fix, burst, "read", "mte2_aiv"),),
        ),)
    dequant_ops = 0
    if path.dequant:
        if path.msd:
            dequant_ops = _MSD_RECONSTRUCT_OPS * elements
        elif path.k_groups > 1 or spec.dtype_a in {"fp8_e4m3", "fp8_e5m2"}:
            dequant_ops = 2 * elements * path.k_groups
        else:
            dequant_ops = _DEQUANT_OPS * elements
    reduce_ops = 0
    if mix_split_k:
        reduce_ops = (splits - 1 + int(spec.has_bias)) * elements
        if spec.output_dtype not in {"fp32", "float32"}:
            reduce_ops += elements
    k_loop_tail = _MX_K_LOOP_TAIL_STAGES if (path.k_groups > 1 and local_passthrough) else 0
    if k_loop_tail:
        stages += (LeafStageSpec(
            "epilogue", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", dequant_ops),)),
            placement=(PipePlacement("aiv", aiv),),
        ),)
        if vector_ops:
            stages += (LeafStageSpec(
                "post_epilogue", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", vector_ops),)),
                placement=(PipePlacement("aiv", aiv),),
            ),)
    else:
        stages += (LeafStageSpec(
            "epilogue", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", dequant_ops + reduce_ops + vector_ops),)),
            placement=(PipePlacement("aiv", aiv),),
        ),)
    if write:
        stages += (LeafStageSpec(
            "gm_write", placement=(PipePlacement("mte3", aiv),),
            hbm_accesses=(_stage_transfer(rank, output, burst, "write", "mte3", port=output_port),),
            stage_role=StageRole.RESULT_STORE,
        ),)
    return stages, k_loop_tail, 0 if publication else fix


def _capability_gap(capability: str, message: str) -> UnmodeledCapabilityError:
    return UnmodeledCapabilityError(
        capability=capability, entry="mx_quant_matrix", code="SIM_CAPABILITY_GAP_V021", message=message,
    )


def _native_nvfp4(pack: str, dtype: str) -> bool:
    return pack.lower() in _NVFP4 or dtype.lower() in _NVFP4


def _matrix_operand(
    spec: MatrixKernelSpec, mx: MxQuantEpilogueParams, ports: tuple[TensorPortContract, ...],
    port: TensorPortContract | None, *, weight: bool, packed_scale: bool = False, native_mx: bool = False,
) -> PostLoadWeightABI:
    dtype, layout, pack, scale_format, mx_scaled, group = (
        (
            spec.dtype_b, spec.layout_b, spec.weight_scale_pack,
            spec.weight_scale_format or mx.weight_scale_dtype, mx.weight_mx_scaled,
            mx.weight_scale_group_size,
        )
        if weight else (
            spec.dtype_a, spec.layout_a, spec.activation_scale_pack,
            spec.activation_scale_format, mx.act_mx_scaled, mx.activation_scale_group_size,
        )
    )
    scale_port = _port(ports, _WEIGHT_SCALES if weight else _ACTIVATION_SCALES)
    if port is not None:
        layout = port.storage_format
        scale_format = port.scale_dtype or scale_format
        group = port.scale_group_size or group
    if scale_port is not None:
        scale_format = scale_port.dtype
        group = scale_port.scale_group_size or group
    nvfp4 = _native_nvfp4(pack, dtype) or (
        dtype == "fp4_e2m1" and group == _NVFP4_GROUP and scale_format in {"fp8_e4m3", "fp8_e4m3fn"}
    )
    if nvfp4:
        if dtype.lower() not in _NVFP4 | {"fp4_e2m1"}:
            raise ValueError("nvfp4_requires_fp4_e2m1")
        dtype = DTypeCode.FP4_E2M1
    mx_scaled = (
        mx_scaled or (native_mx and not scale_format and not group)
        or dtype in _MX_DTYPES or scale_format in _E8M0
        or (port is not None and port.scale_plane == "e8m0_block1x32")
    )
    scale_bytes = _SCALE_BYTES.get("int64" if packed_scale else scale_format, 0)
    if port is not None and port.scales.packing == ScalePacking.SCALE_OFFSET.value and not packed_scale and spec.n and spec.k:
        cells = (spec.n if weight else spec.m) * (_ceil(spec.k, group) if group else 1) * spec.batch_groups
        scale_bytes, remainder = divmod(port.scale_bytes, cells)
        if remainder or not scale_bytes:
            raise ModelingError("matrix_scale_offset_cell_size_invalid")
    elif (weight and spec.n and not packed_scale and not group and not spec.grouped.present
          and port is not None and port.scale_plane == "per_channel_fp32" and len(port.scale_shape) == 3):
        scale_bytes, remainder = divmod(port.scale_bytes, spec.n)
        if remainder:
            raise ModelingError("batched_weight_scale_channels_not_uniform")
    if not scale_bytes and pack == "per_token":
        scale_bytes = _SCALE_BYTES["fp32"]
    return _operand(dtype, layout, mx_scaled, group, scale_bytes, nvfp4=nvfp4)


def _bounds(
    work: ResourceWorkTerms, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    *, read_bytes: int, write_bytes: int,
) -> TheoreticalLowerBound:
    cube_us = sum(ops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype, ops in work.aic_flops)
    compute_us = max(
        cube_us,
        work.vector_time_us(dict(hw.vector_peaks_tflops)),
        work.fixpipe_bytes * 1e6 / arch.chip_pipe_rate("fixpipe") if work.fixpipe_bytes else 0,
    )
    read_us = read_bytes / (arch.hbm_read_gbps * 1000) if read_bytes else 0
    write_us = write_bytes / (arch.hbm_write_gbps * 1000) if write_bytes else 0
    hbm_us = hbm_service_time(read_us, write_us, arch.hbm_rw_alpha)
    return TheoreticalLowerBound(compute_us, hbm_us, 0, l_star_us=max(compute_us, hbm_us))


def _quantized_ports(
    op: PhysicalKernelOp, shape: tuple[int, ...], dtype: str, *, flat: bool,
) -> tuple[tuple[TensorPortContract, ...], tuple[int, ...]]:
    rows, width = prod(shape[:-1]), shape[-1]
    payload_bytes = _ceil(rows * width * _BITS[dtype], 8)
    plane: ScalePlaneKind
    scale_dtype: DTypeCode
    if flat:
        scale_shape, scale_bytes = shape[:-1], rows * _SCALE_BYTES["fp32"]
        plane, scale_dtype, group_size = "per_token_fp32", DTypeCode.FP32, width
    else:
        scale_shape = (*shape[:-1], _ceil(width, _MX_PAIR), 2)
        scale_bytes = prod(scale_shape)
        plane, scale_dtype, group_size = "e8m0_block1x32", DTypeCode.FP8_E8M0, _MX_GROUP
    output = _port(op.output_ports, _OUTPUT_PORTS)
    scale = _port(op.output_ports, _OUTPUT_SCALES)
    if output is None:
        if op.output_ports:
            raise ValueError("mx_quantizer_output_port_required")
        output = TensorPortContract("y", "ND", parse_dtype_code(dtype), shape, shape, payload_bytes, payload_bytes)
    if scale is not None:
        shape_matches = prod(scale.logical_shape) == rows if flat else scale.logical_shape == scale_shape
        if not shape_matches or scale.physical_bytes < scale_bytes:
            raise ValueError("mx_quantizer_scale_port_geometry_mismatch")
        ports = tuple(replace(port, quant_already_materialized=True) if port is output else port
                      for port in op.output_ports)
        writes = (
            0 if output.onchip_ub_resident else max(payload_bytes, output.physical_bytes),
            0 if scale.onchip_ub_resident else scale.physical_bytes,
        )
        return ports, writes
    output = replace(
        output, scales=ScalePlane(
            plane, scale_dtype, output.scales.packing, scale_shape, max(scale_bytes, output.scale_bytes), group_size,
        ),
        quant_already_materialized=True,
    )
    return (output,), (() if output.onchip_ub_resident else
                       (max(payload_bytes, output.physical_bytes), output.scale_bytes))


def _kronecker_stages(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, stream: StreamOverlapContract,
    rows: int, dtype: Literal["bf16", "fp16"],
    factors: tuple[TensorPortContract, TensorPortContract],
) -> tuple[tuple[LeafStageSpec, ...], int]:
    p1, p2 = factors
    height, width = p1.logical_shape[0], p2.logical_shape[0]
    elem_bytes = _BITS[dtype] // 8
    input_bytes = rows * height * width * elem_bytes
    cores = stream.aic_core_partition or tuple(range(arch.aic_count))
    stages: list[LeafStageSpec] = []
    for name, m, n, k, batch, factor in (
        ("right", rows * height, width, width, 1, p2),
        ("left", height, width, height, rows, p1),
    ):
        units = cores[: batch * _ceil(m, 16) * _ceil(n, 16)]
        issued = 2 * batch * _align(m, 16) * _align(n, 16) * _align(k, 16)
        stages.extend((
            LeafStageSpec(
                f"load_{name}",
                ResourceWorkTerms(mte1_bytes=input_bytes + max(factor.physical_bytes, k * k * elem_bytes)),
                placement=(PipePlacement("mte1", units),),
                caps=(matrix_load_cap(hw, arch, len(units), a_bytes=input_bytes,
                                      b_bytes=max(factor.physical_bytes, k * k * elem_bytes), transpose_b=False),),
            ),
            LeafStageSpec(
                f"kronecker_{name}", ResourceWorkTerms(aic_flops=((dtype, issued),)),
                placement=(PipePlacement("aic", units),),
            ),
            LeafStageSpec(
                f"publish_{name}", ResourceWorkTerms(fixpipe_bytes=input_bytes),
                placement=(PipePlacement("fixpipe", units),),
                caps=(matrix_fixpipe_terms(hw, arch, len(units), in_bytes=input_bytes, out_bytes=input_bytes)[0],),
            ),
        ))
    return tuple(stages), 2 * rows * height * width * (height + width)


def _quantizer_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
    stream: StreamOverlapContract, capture: CaptureEligibility,
) -> LeafExecutionProgram:
    abi = op.abi_binding
    flat = abi.implementation_id == cann_symbols.FlatQuantV2
    if abi.aclnn_symbol != abi.implementation_id:
        raise ValueError("mx_quantizer_symbol_mismatch")
    if not flat and not _uses_arch35_matrix(hw):
        raise _capability_gap(abi.aclnn_symbol, "DynamicMxQuant requires Arch35 MX vector support")
    spec = op.spec
    source = _port(op.input_ports, _ACTIVATION_PORTS)
    if isinstance(spec, VectorNormKernelSpec) and spec.variant == "quantize":
        if not flat and spec.quant_group_size not in {0, _MX_GROUP}:
            raise ValueError("dynamic_mx_quant_requires_group_32")
        rows, width, dtype, out_dtype = spec.rows, spec.width, spec.input_dtype, spec.output_dtype
    elif flat and isinstance(spec, MatrixKernelSpec):
        rows, width, dtype, out_dtype = spec.m, spec.k, spec.dtype_a, DTypeCode.INT4
    else:
        raise ValueError(f"mx_quantizer_spec_required:{spec.kind}")
    if min(rows, width) <= 0 or (
        source is not None and (not source.logical_shape or prod(source.logical_shape) != rows * width)
    ):
        raise ValueError("mx_quantizer_input_geometry_mismatch")
    output = _port(op.output_ports, _OUTPUT_PORTS)
    output_shape = output.logical_shape if output is not None else ()
    shape = (
        output_shape if output_shape and output_shape[-1] == width and prod(output_shape[:-1]) == rows
        else (rows, width)
    )
    precision = _QUANTIZER_INPUT_PRECISION.get(dtype)
    if precision is None:
        raise _capability_gap(abi.aclnn_symbol, f"unsupported quantizer input dtype {dtype}")
    if out_dtype not in ({"int4", "int4_pack"} if flat else _MX_DTYPES | {"fp8_e4m3", "fp8_e4m3fn"}):
        raise _capability_gap(abi.aclnn_symbol, f"unsupported quantizer output dtype {out_dtype}")

    transforms: tuple[LeafStageSpec, ...] = ()
    factors: tuple[TensorPortContract, ...] = ()
    useful_flops: tuple[tuple[ComputePrecision, int], ...] = ()
    if flat:
        p1 = _port(op.input_ports, frozenset({"kronecker_p1", "p1"}))
        p2 = _port(op.input_ports, frozenset({"kronecker_p2", "p2"}))
        if p1 is None or p2 is None:
            raise ValueError("flatquant_kronecker_factors_required")
        factors = (p1, p2)
        if any(
            factor.dtype != dtype or len(factor.logical_shape) != 2
            or factor.logical_shape[0] != factor.logical_shape[1] or factor.logical_shape[0] <= 0
            for factor in factors
        ) or p1.logical_shape[0] * p2.logical_shape[0] != width:
            raise ValueError("flatquant_kronecker_geometry_mismatch")
        transforms, useful = _kronecker_stages(hw, arch, stream, rows, precision, (p1, p2))
        useful_flops = ((precision, useful),)

    rank = op.occurrence_key[2]
    burst, sector = arch.hbm_burst_granule_bytes, arch.l2_sector_bytes
    source_size = _ceil(rows * width * _BITS[dtype], 8)
    inputs = [
        max(source_size, source.physical_bytes) if source is not None else source_size,
        *(max(factor.physical_bytes, prod(factor.logical_shape) * _BITS[dtype] // 8) for factor in factors),
    ]
    copy: PipeName = "mte2_aic" if flat else "mte2_aiv"
    accesses = tuple(
        _read_access(rank, sector, burst, _Panels(size, size, 0), copy, False, operand_port=_operand_port(port))
        for port, size in zip((source, *factors), inputs, strict=True)
        if port is None or not port.onchip_ub_resident
    )
    ports, writes = _quantized_ports(op, shape, out_dtype, flat=flat)
    read = sum(int(access.dram_service_bytes) for access in accesses)
    write = sum(_align(size, burst) for size in writes)
    aligned = sum(access.aligned_bytes for access in accesses)
    # Per group: abs, max reduction, one scale choice, then multiply and convert each element.
    vector: tuple[tuple[ComputePrecision, int], ...] = (("fp32", 4 * rows * width),)
    aiv = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    stages = (
        LeafStageSpec("gm_read", ResourceWorkTerms(hbm_read_bytes=read), hbm_accesses=accesses,
                      stage_role=StageRole.GM_READ),
        *transforms,
        LeafStageSpec("quantize", ResourceWorkTerms(aiv_ops_by_dtype=vector), placement=(PipePlacement("aiv", aiv),)),
        LeafStageSpec("gm_write", ResourceWorkTerms(mte3_bytes=sum(writes), hbm_write_bytes=write)),
    )
    work = ResourceWorkTerms(
        aic_flops=((precision, sum(stage.work.total_aic_flops for stage in transforms)),) if flat else (),
        aiv_ops_by_dtype=vector, mte1_bytes=sum(stage.work.mte1_bytes for stage in transforms),
        mte2_aic_bytes=aligned if flat else 0, mte2_aiv_bytes=0 if flat else aligned,
        fixpipe_bytes=sum(stage.work.fixpipe_bytes for stage in transforms),
        mte3_bytes=sum(writes), hbm_read_bytes=read, hbm_write_bytes=write,
    )
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if flat else "AIV", capture,
        _bounds(work, hw, arch, read_bytes=read, write_bytes=write),
        hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, stream,
        emitted_ports=ports, stages=stages,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes, l2_miss_bytes=aligned,
            hbm_read_bytes=read, hbm_write_bytes=write,
        ),
        sync_edges=tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)),
        useful_flops=Metric.present(useful_flops),
    )


@dataclass(frozen=True, slots=True)
class _MxLaunch:
    """Resolved MX operands, compute path and hardware assigned to a single launch."""

    op: PhysicalKernelOp
    spec: MatrixKernelSpec
    hw: ResolvedHardwareEnv
    arch: DieMicroarchSpec
    mx: MxQuantEpilogueParams
    rows: tuple[int, ...]
    precision: ComputePrecision
    stream: StreamOverlapContract
    gated: bool
    a_abi: PostLoadWeightABI
    b_abi: PostLoadWeightABI
    activation_port: TensorPortContract | None
    weight_port: TensorPortContract | None
    prologue: LeafStageSpec | None
    path: _Path


@dataclass(frozen=True, slots=True)
class _MxPanels:
    """Admitted payload and scale visits and available owners before split-K."""

    a_resident: bool
    activation_copy_rate: float | None
    b_resident: bool
    burst: int
    deepgemm: bool
    epilogue: bool
    group: GroupedMatrixParams | None
    left: _Panels
    mx_cube: bool
    native_tiles: tuple[int, int] | None
    owners: tuple[int, ...]
    pipelined: bool
    rank: int
    right: _Panels
    sector: int
    traffic: _OperandTraffic


def _plan_mx_panels(launch: _MxLaunch) -> _MxPanels:
    op, spec, hw = launch.op, launch.spec, launch.hw
    arch, mx, rows = launch.arch, launch.mx, launch.rows
    precision, stream, a_abi = launch.precision, launch.stream, launch.a_abi
    b_abi, activation_port, weight_port = launch.b_abi, launch.activation_port, launch.weight_port
    path = launch.path
    group = spec.grouped.value if spec.grouped.present else None
    a_resident = activation_port is not None and activation_port.onchip_ub_resident
    b_resident = weight_port is not None and weight_port.onchip_ub_resident
    deepgemm = op.abi_binding.implementation_id.startswith("deepgemm_")
    rank = op.occurrence_key[2]
    owners = stream.aic_core_partition or tuple(range(arch.aic_count))
    epilogue = launch.gated or mx.epilogue_activation != ActivationOp.NONE.value or bool(mx.epilogue_quant_dtype)
    int8_l2 = (
        op.abi_binding.implementation_id in _INT8_L2_IMPLEMENTATIONS
        and precision == a_abi.resident_format == b_abi.resident_format == DTypeCode.INT8.value
        and hw.l2_service_bytes_per_s > 0
    )
    pipelined = (
        group is None
        and (int8_l2 or path.msd or path.expand_both or path.local)
        and launch.prologue is None
        and not any(event.wait_stage for event in stream.wait_events)
        and not any(event.signal_stage for event in stream.signal_events)
    )
    activation_copy_rate = None
    arch22 = hw.arch_preset == DAV_2201_PRESET or (not hw.arch_preset and hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value})
    if (pipelined and int8_l2 and arch22
            and not (a_resident or spec.transpose_a) and spec.transpose_b):
        per_aic = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
        if per_aic.found:
            activation_copy_rate = per_aic.value * arch.aic_count
    native_tiles = None
    if pipelined and not (spec.tile_m or spec.tile_n):
        native_tiles = _native_tiles(spec, hw, arch, spec.m, a_abi, b_abi, precision, len(owners),
                                     activation_copy_rate=activation_copy_rate, dual_level=path.dual_level)
    admission_view = hw.admission_memory_view if isinstance(hw, _AdmissionMemoryCarrier) else None
    if admission_view is None and isinstance(op, _AdmissionMemoryCarrier):
        admission_view = op.admission_memory_view
    traffic = _operand_traffic(spec, arch, rows, a_abi, b_abi, deepgemm, rank, admission_view,
                               native_tiles=native_tiles,
                               int8_l2_owners=len(owners) if pipelined and int8_l2 else 0)
    # A single INT8 output tile has no inter-tile L2 reuse and keeps its
    # operand loads together in the ordinary single-tile DAG.
    pipelined = pipelined and (not int8_l2 or traffic.tile_count > 1)
    left, right = traffic.left, traffic.right
    # MSD splits the original activation once. The second stage reuses
    # packed rows across N, so its producer must not repeat per tile.
    if path.msd or path.expand_both:
        a_payload = sum(_matrix_bytes(a_abi, r, spec.k)[0] for r in rows)
        left = _Panels(a_payload + left.scales, a_payload + left.scale_misses, left.scales, left.scale_misses)
    if path.expand_both:
        b_payload = sum(bool(r) for r in rows) * _matrix_bytes(b_abi, spec.n, spec.k)[0]
        right = _Panels(b_payload + right.scales, b_payload + right.scale_misses, right.scales, right.scale_misses)
    mx_cube = a_abi.scale_pair_padded or b_abi.scale_pair_padded
    sector, burst = arch.l2_sector_bytes, arch.hbm_burst_granule_bytes
    return _MxPanels(
        a_resident=a_resident, activation_copy_rate=activation_copy_rate, b_resident=b_resident,
        burst=burst, deepgemm=deepgemm, epilogue=epilogue, group=group, left=left, mx_cube=mx_cube,
        native_tiles=native_tiles, owners=owners, pipelined=pipelined, rank=rank, right=right,
        sector=sector, traffic=traffic,
    )


@dataclass(frozen=True, slots=True)
class _MxGrid:
    """Issued rows, K partitions, Cube waves and actual output extent."""

    active_rows: int
    aic: tuple[int, ...]
    aiv: tuple[int, ...]
    atomic_split_k: bool
    bypass: bool
    grid_rows: tuple[int, ...]
    issued: int
    k_fractals: int
    k_issued: int
    m_issued: int
    mix_split_k: bool
    n_issued: int
    output_bytes: int
    output_port: Slot[PortName]
    output_width: int
    owner_waves: int
    ports: tuple[TensorPortContract, ...]
    quantum: int
    requested_k: int
    splits: int
    tm: int
    tn: int
    wave: MatrixWave
    write: bool


def _plan_mx_grid(launch: _MxLaunch, plan: _MxPanels) -> _MxGrid:
    op, spec, hw = launch.op, launch.spec, launch.hw
    arch, mx, rows = launch.arch, launch.mx, launch.rows
    precision, stream, a_abi = launch.precision, launch.stream, launch.a_abi
    b_abi, path = launch.b_abi, launch.path
    group, mx_cube, owners = plan.group, plan.mx_cube, plan.owners
    traffic = plan.traffic
    active_rows = spec.m * spec.batch_groups
    output_rows = max(active_rows, group.allocated_rows) if group and plan.deepgemm else active_rows
    output_width = spec.n // 2 if launch.gated else spec.n
    output_bytes, ports, output_port = _output(spec, mx, op, output_rows, output_width)
    write = any(not port.onchip_ub_resident for port in ports)
    quantum = _MX_PAIR if mx_cube else _FRACTAL_NZ_C0_BITS // _BITS[precision]
    k_issued = _align(spec.k, quantum)
    k_fractals = k_issued // quantum
    # The L1 DMA and L0 LoadData extents are independent. Request a full
    # ND row line when it fits the 256/512 K MX panel family. Explicit
    # tiling and the resident L1 slot limit remain authoritative.
    request = _MX_MTE1_BYTES_PER_CYCLE * 8 // _BITS[precision]
    if mx_cube and b_abi.storage_format == PhysicalLayout.ND.value and spec.transpose_b:
        request = min(_MX_L1_SLOTS * _MX_WIDE_TILE, arch.l2_line_bytes * 8 // _BITS[b_abi.resident_format])
    requested_k = spec.tile_k or mx.l1_k_tile or request
    split_limit = spec.split_k
    if (group is None and not plan.deepgemm and mx_cube
            and not (path.widen_b or path.dequant or plan.epilogue or launch.prologue or spec.tile_m or spec.tile_n or spec.tile_k)):
        split_limit = matrix_split_k(spec, hw, len(owners), traffic.tile_count,
                                     _align(requested_k, quantum), whole_wave=True)
    splits = min(split_limit, k_fractals)
    atomic_split_k = (
        splits > 1
        and not (
            path.dequant or path.widen_b or path.msd or path.expand_both
            or plan.epilogue or spec.has_bias or launch.prologue is not None
        )
        and spec.output_dtype in _FIXPIPE_ATOMIC_ADD_DTYPES
    )
    mix_split_k = splits > 1 and not atomic_split_k
    grid_rows = rows if group or a_abi.storage_format == PhysicalLayout.ND.value else tuple(max(r, spec.padded_m) for r in rows)
    m_issued = sum(_align(row * (2 if path.msd else 1), _FRACTAL_NZ_M_ALIGN) for row in grid_rows)
    n_issued = _align(spec.n, _FRACTAL_NZ_M_ALIGN)
    issued = 2 * m_issued * n_issued * k_issued
    owner_tiles = traffic.tile_count * splits
    aic = owners[:owner_tiles]
    if path.dequant or path.widen_b or path.expand_both or plan.epilogue:
        aiv = matrix_paired_aivs(stream, arch, aic, both=path.local or path.msd or path.widen_b)
    elif mix_split_k:
        aiv_pool = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        aiv = aiv_pool[:min(len(aiv_pool), _MX_L1_SLOTS * traffic.tile_count)]
    else:
        aiv = ()
    default_m, default_n = plan.native_tiles or (_DEFAULT_TILE_MN, _DEFAULT_TILE_MN)
    tm = _align(min(max(grid_rows), spec.tile_m or (group.base_m if group else 0) or default_m), _FRACTAL_NZ_M_ALIGN)
    tn = _align(min(spec.n, spec.tile_n or (group.base_n if group else 0) or default_n), _FRACTAL_NZ_M_ALIGN)
    wave = matrix_wave(grid_rows, spec.n, tm, tn, len(aic), k_fractals, splits,
                       a_bits=_BITS[precision], b_bits=_BITS[precision], msd=path.msd)
    owner_waves = wave.waves
    bypass = spec.l2_weight_cache_disable or max(rows) <= tm
    return _MxGrid(
        active_rows=active_rows, aic=aic, aiv=aiv, atomic_split_k=atomic_split_k, bypass=bypass,
        grid_rows=grid_rows, issued=issued, k_fractals=k_fractals, k_issued=k_issued, m_issued=m_issued,
        mix_split_k=mix_split_k, n_issued=n_issued, output_bytes=output_bytes, output_port=output_port,
        output_width=output_width, owner_waves=owner_waves, ports=ports, quantum=quantum,
        requested_k=requested_k, splits=splits, tm=tm, tn=tn, wave=wave, write=write,
    )


@dataclass(frozen=True, slots=True)
class _MxReads:
    """Port-resolved GM traffic with independent cold and warm service ceilings."""

    a_scale_ub: bool
    accesses: tuple[DirectionalHbmAccess, ...]
    activation_reads: tuple[DirectionalHbmAccess, ...]
    aiv_mx_scale: bool
    auxiliary: tuple[DirectionalHbmAccess, ...]
    b_scale_ub: bool
    caps: tuple[PipeCapTerm, ...]
    cold_hbm_bps: float
    read_stage: LeafStageSpec
    warm_mte2_bps: float
    weight_gm: _Panels
    weight_reads: tuple[DirectionalHbmAccess, ...]


def _plan_mx_reads(launch: _MxLaunch, plan: _MxPanels, grid: _MxGrid) -> _MxReads:
    op, spec, hw = launch.op, launch.spec, launch.hw
    arch, b_abi, activation_port = launch.arch, launch.b_abi, launch.activation_port
    weight_port, path = launch.weight_port, launch.path
    burst, rank, sector = plan.burst, plan.rank, plan.sector
    aic, aiv, wave = grid.aic, grid.aiv, grid.wave
    a_scale = _port(op.input_ports, _ACTIVATION_SCALES)
    b_scale = _port(op.input_ports, _WEIGHT_SCALES)
    a_scale_ub = a_scale.onchip_ub_resident if a_scale is not None else plan.a_resident
    b_scale_ub = launch.prologue is None and (b_scale.onchip_ub_resident if b_scale is not None else plan.b_resident)
    activation_reads = _panel_reads(
        rank, sector, burst, plan.left.gm_reads(plan.a_resident, a_scale_ub),
        "mte2_aiv" if path.msd or path.expand_both else "mte2_aic", False,
        activation_port, a_scale, scale_name="scale_a",
    )
    tag_bypass = spec.l2_weight_cache_disable and weight_port is None
    aiv_mx_scale = path.widen_b and b_abi.scale_pair_padded and arch.has_ub_to_l1
    weight_gm = plan.right.gm_reads(plan.b_resident, b_scale_ub)
    weight_reads = _panel_reads(
        rank, burst if grid.bypass else sector, burst, weight_gm,
        "mte2_aiv" if path.widen_b or path.expand_both else "mte2_aic", tag_bypass,
        weight_port, b_scale, scale_name="scale_b", packed_scale=launch.prologue is not None,
        scale_copy="mte2_aiv" if aiv_mx_scale else "mte2_aic",
    )
    caps: tuple[PipeCapTerm, ...] = ()
    if plan.activation_copy_rate and plan.pipelined:
        activation_reads = tuple(replace(access, l2_hits_on_copy_pipe=True) for access in activation_reads)
    auxiliary: tuple[DirectionalHbmAccess, ...] = ()
    offset = _port(op.input_ports, _WEIGHT_OFFSETS)
    if offset and offset.physical_bytes:
        if weight_port and weight_port.scales.packing == ScalePacking.SCALE_OFFSET.value:
            raise ModelingError("matrix_offset_declared_twice")
        if not offset.onchip_ub_resident:
            auxiliary += (_stage_transfer(rank, offset.physical_bytes, burst, "read", "mte2_aic",
                                          port=_operand_port(offset)),)
    if spec.has_bias:
        bias = _port(op.input_ports, frozenset({"bias"}))
        if bias is None or not bias.onchip_ub_resident:
            size = bias.physical_bytes if bias else spec.n * _L0C_ELEMENT_BYTES
            auxiliary += (_stage_transfer(rank, size, burst, "read", "mte2_aic", port=_operand_port(bias)),)
    accesses = activation_reads + weight_reads + auxiliary
    cold_hbm_bps = 0.0
    warm_mte2_bps = 0.0
    owner_copy_ms = 0.0
    if accesses:
        nominal_mte2 = matrix_copy_rate(hw, arch, len(aic))
        warm = hw.warm_aic_mte2_bw(len(aic))
        if warm.found:
            warm_mte2_bps = min(nominal_mte2, warm.value)
        else:
            hit_band = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
            warm_mte2_bps = min(nominal_mte2, hit_band.value * len(aic)) if hit_band.found else nominal_mte2
        if plan.activation_copy_rate and plan.pipelined:
            warm_mte2_bps = min(warm_mte2_bps, plan.activation_copy_rate * len(aic) / arch.aic_count)
        if wave.copy < 1:
            # The busiest owner advances at the unshared MTE2 rate.
            # Enforce that time per K panel, independently of how the
            # aggregate DMA's residual sectors are assigned to the tail.
            logical = sum(x.logical_bytes for x in accesses if x.copy_pipe == TransferPipe.MTE2_AIC.value)
            owner_copy_ms = logical * _MS_PER_SECOND / (wave.copy * warm_mte2_bps)
        nominal_hbm_r = arch.hbm_read_gbps * 1e9
        hbm_r_bps = min(nominal_hbm_r, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(nominal_hbm_r))
        if path.widen_b or path.expand_both:
            aiv_dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == TransferPipe.MTE2_AIV_DRAM.value), 0.0)
            cold_hbm_bps = min(hbm_r_bps, aiv_dram) if aiv_dram > 0 else hbm_r_bps
        else:
            cold = hw.cold_aic_hbm_bw(len(aic))
            if cold.found:
                cold_hbm_bps = min(hbm_r_bps, cold.value)
            else:
                aic_dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == TransferPipe.MTE2_AIC_DRAM.value), 0.0)
                cold_hbm_bps = min(hbm_r_bps, aic_dram) if aic_dram > 0 else hbm_r_bps
            cold_hbm_bps = min(cold_hbm_bps, warm_mte2_bps)
        if cold_hbm_bps > 0:
            caps += (PipeCapTerm("hbm_r", cold_hbm_bps / 1000.0, rate_scope="chip_total"),)
        if warm_mte2_bps > 0:
            caps += (PipeCapTerm("mte2_aic", warm_mte2_bps / 1000.0, rate_scope="chip_total"),)
    placement: tuple[PipePlacement, ...] = (PipePlacement("mte2_aic", aic),)
    if any(access.copy_pipe == TransferPipe.MTE2_AIV.value for access in accesses):
        placement += (PipePlacement("mte2_aiv", aiv),)
    read_stage = LeafStageSpec("gm_read", hbm_accesses=accesses, placement=placement, caps=caps,
                               latency_ms=owner_copy_ms, latency_from_first_service=bool(owner_copy_ms),
                               stage_role=StageRole.GM_READ)
    return _MxReads(
        a_scale_ub=a_scale_ub, accesses=accesses, activation_reads=activation_reads,
        aiv_mx_scale=aiv_mx_scale, auxiliary=auxiliary, b_scale_ub=b_scale_ub, caps=caps,
        cold_hbm_bps=cold_hbm_bps, read_stage=read_stage, warm_mte2_bps=warm_mte2_bps,
        weight_gm=weight_gm, weight_reads=weight_reads,
    )


@dataclass(frozen=True, slots=True)
class _MxLoads:
    """Resident L1 and L0 panels with serial MTE2 operand service."""

    cold_hbm_bps: float
    elapsed_copy: bool
    l0_k: int
    l0_slots: int
    l1_slots: int
    left_payload: int
    load: LeafStageSpec
    panel_k: int
    read_stage: LeafStageSpec
    right_payload: int
    scale_k: int
    scale_l1: int
    step_bytes: int


def _plan_mx_loads(launch: _MxLaunch, plan: _MxPanels, grid: _MxGrid, reads: _MxReads) -> _MxLoads:
    spec, hw, arch = launch.spec, launch.hw, launch.arch
    mx, precision, a_abi = launch.mx, launch.precision, launch.a_abi
    b_abi, path = launch.b_abi, launch.path
    left, mx_cube, right = plan.left, plan.mx_cube, plan.right
    aic, grid_rows, k_issued = grid.aic, grid.grid_rows, grid.k_issued
    m_issued, n_issued, quantum = grid.m_issued, grid.n_issued, grid.quantum
    requested_k, splits, tm = grid.requested_k, grid.splits, grid.tm
    tn, wave = grid.tn, grid.wave
    cold_hbm_bps, read_stage, warm_mte2_bps = reads.cold_hbm_bps, reads.read_stage, reads.warm_mte2_bps
    weight_gm, weight_reads = reads.weight_gm, reads.weight_reads
    left_payload, right_payload = left.requests - left.scales, right.requests - right.scales
    l0a_bytes = _ceil(m_issued * _ceil(spec.n, tn) * k_issued * _BITS[precision], 8)
    l0b_bytes = _ceil(n_issued * sum(_ceil(r, tm) for r in grid_rows) * k_issued * _BITS[precision], 8)
    l0_scale_a = (
        m_issued * _ceil(spec.n, tn) * _ceil(k_issued, a_abi.scale_group_size) * a_abi.scale_elem_bytes
        if a_abi.scale_group_size > 0 and (a_abi.scale_pair_padded or a_abi.aux_bytes_fixed_per_tensor) else 0
    )
    l0_scale_b = (
        n_issued * sum(_ceil(r, tm) for r in grid_rows) * _ceil(k_issued, b_abi.scale_group_size) * b_abi.scale_elem_bytes
        if b_abi.scale_group_size > 0 and (b_abi.scale_pair_padded or b_abi.aux_bytes_fixed_per_tensor) else 0
    )
    scale_bytes = l0_scale_a + l0_scale_b
    load_cap = matrix_load_cap(
        hw, arch, len(aic), a_bytes=l0a_bytes, b_bytes=l0b_bytes,
        transpose_a=spec.transpose_a, transpose_b=spec.transpose_b,
        fp4=_BITS[precision] == 4, scale_bytes=scale_bytes, native_mx=path.local,
        l0_fractions=wave.l0_fractions, scale_a_bytes=l0_scale_a,
    )
    transferred = l0a_bytes + l0b_bytes + (scale_bytes if path.local else 0)
    load = LeafStageSpec("load_operands", ResourceWorkTerms(mte1_bytes=transferred),
                         caps=(load_cap,), placement=(PipePlacement("mte1", aic),), stage_role=StageRole.LOAD_L0)
    l1_slots = _A5_L1_SLOTS if path.local else _MX_L1_SLOTS
    scale_rows = tm * a_abi.scale_pair_padded + tn * b_abi.scale_pair_padded
    slice_k = _ceil(grid.k_fractals, splits) * quantum
    scale_k = min(_MX_SCALE_L1_K, slice_k)
    scale_slots = min(_MX_L1_SLOTS, _ceil(slice_k, scale_k))
    scale_l1 = scale_slots * scale_rows * scale_k // _MX_GROUP
    l1_available = arch.l1_bytes - scale_l1
    step_bytes = sum(sum(_matrix_bytes(abi, extent, quantum)) for abi, extent in ((a_abi, tm), (b_abi, tn)))
    step_bytes -= scale_rows * quantum // _MX_GROUP
    if path.widen_b:
        step_bytes += tn * quantum // 2
    if mx_cube and step_bytes * _ceil(requested_k, quantum) * l1_slots > l1_available:
        # Keep the continuous K extent and use the two physical ping-pong
        # buffers before shrinking a panel to make room for prefetch.
        l1_slots = _MX_L1_SLOTS
    resident_k = l1_available // (l1_slots * step_bytes) * quantum
    if not (spec.tile_k or mx.l1_k_tile):
        while requested_k > resident_k and requested_k > quantum:
            requested_k //= 2
    if path.k_groups > 1 and not spec.tile_k:
        group_k = mx.weight_scale_group_size if path.dual_level else _FP8_GROUP
        requested_k = min(requested_k, group_k)
    slice_fractals = grid.k_fractals // splits
    max_panel_k = slice_fractals * quantum if splits > 1 else k_issued
    panel_k = min(_align(requested_k, quantum), resident_k, max_panel_k)
    if panel_k <= 0:
        raise ModelingError("quant_matrix_l1_cannot_hold_fractal")
    elapsed_copy = False
    if (mx_cube and cold_hbm_bps and weight_reads and b_abi.storage_format == PhysicalLayout.ND.value
            and spec.transpose_b and weight_reads[0].copy_pipe == TransferPipe.MTE2_AIC.value):
        # A transposed view of [N,ceil(K/64),2] retains the original
        # K-contiguous pitch. Scale and payload DMAs have different K.
        bits = _BITS[b_abi.resident_format]
        weight_s = matrix_strided_service(
            hw, weight_gm.misses - weight_gm.scale_misses, _ceil(panel_k * bits, 8), _ceil(spec.k * bits, 8),
            bypass=spec.l2_weight_cache_disable, contiguous_rate=cold_hbm_bps,
        )
        if weight_gm.scale_misses:
            weight_s += matrix_strided_service(
                hw, weight_gm.scale_misses, scale_k // _MX_GROUP, 2 * _ceil(spec.k, _MX_PAIR),
                bypass=spec.l2_weight_cache_disable, contiguous_rate=cold_hbm_bps,
            )
        misses = sum(access.dram_service_bytes for access in reads.accesses if access.copy_pipe == TransferPipe.MTE2_AIC.value)
        cold_s = weight_s + (misses - weight_gm.misses) / cold_hbm_bps
        # Like the dense full-grid 2D path, the elapsed P01 surface
        # includes first service. A partial grid still needs its own ramp.
        elapsed_copy = len(aic) == arch.aic_count and weight_s > weight_gm.misses / cold_hbm_bps
        # A and B issue serially on each MTE2. Overlap each operand's
        # outstanding DRAM requests with its own L2 hits and line fills.
        warm_cap = warm_mte2_bps
        a_bytes = sum(access.aligned_bytes for access in reads.activation_reads if access.copy_pipe == TransferPipe.MTE2_AIC.value)
        b_bytes = sum(access.aligned_bytes for access in weight_reads)
        copy_s = max(a_bytes / warm_cap, cold_s - weight_s) + max(b_bytes / warm_cap, weight_s)
        # Bind the incremental cold service only to outstanding misses.
        # A live replay that resolves all accesses to L2 retains warm BW.
        cold_hbm_bps = misses / cold_s
        read_rate = misses / copy_s if weight_s > b_bytes / warm_cap else cold_hbm_bps
        read_stage = replace(read_stage, caps=(PipeCapTerm("hbm_r", read_rate / _MS_PER_SECOND), *reads.caps[1:]))
    # One L1 stage can supply multiple ping-pong LoadData microtiles.
    # Limit their K in whole NZ fractals, independently for A and B.
    l0_slots = 2 if path.local else 1
    l0_k = min(panel_k, arch.l0a_bytes * 8 // (l0_slots * tm * _BITS[precision]),
               arch.l0b_bytes * 8 // (l0_slots * tn * _BITS[precision]))
    l0_k = l0_k // quantum * quantum
    if not l0_k:
        raise ModelingError("quant_matrix_l0_cannot_hold_fractal")
    return _MxLoads(
        cold_hbm_bps=cold_hbm_bps, elapsed_copy=elapsed_copy, l0_k=l0_k, l0_slots=l0_slots,
        l1_slots=l1_slots, left_payload=left_payload, load=load, panel_k=panel_k, read_stage=read_stage,
        right_payload=right_payload, scale_k=scale_k, scale_l1=scale_l1, step_bytes=step_bytes,
    )


def _mx_memory(
    launch: _MxLaunch, plan: _MxPanels, grid: _MxGrid, reads: _MxReads, loads: _MxLoads,
    stages: tuple[LeafStageSpec, ...], total: ResourceWorkTerms, l1_bytes: int, workspace: int,
) -> MemoryFootprintDelta:
    spec, arch, mx = launch.spec, launch.arch, launch.mx
    precision, path = launch.precision, launch.path
    aic, aiv, tm = grid.aic, grid.aiv, grid.tm
    tn = grid.tn
    l0_k = loads.l0_k
    if grid.mix_split_k:
        workspace += grid.active_rows * spec.n * grid.splits * _L0C_ELEMENT_BYTES
    elif not path.local and (path.dequant or plan.epilogue):
        workspace += min(_QUANT_RING_BYTES, _MX_L1_SLOTS * len(aic) * tm * tn * _L0C_ELEMENT_BYTES)
    l0c_slots = _DUAL_L0C_SLOTS if path.dual_level else _A5_L0C_SLOTS if path.local else 1
    l0c = tm * tn * _L0C_ELEMENT_BYTES * l0c_slots
    if l0c > arch.l0c_bytes:
        raise ModelingError(f"quant_matrix_l0c_capacity:{l0c}>{arch.l0c_bytes}")
    ub_peak = 0
    if aiv:
        aiv_per_aic = max(1, len(aiv) // len(aic))
        if path.widen_b:
            ub_peak = max(
                ub_peak,
                _MX_L1_SLOTS * _ceil(_ceil(tn, aiv_per_aic) * l0_k * _MX_UNPACK_UB_NIBBLES, 2),
            )
            if reads.aiv_mx_scale:
                # One input and one transposed scale panel per paired vector.
                ub_peak += 2 * _ceil(tn, aiv_per_aic) * loads.scale_k // _MX_GROUP
        if path.msd:
            ub_peak = max(ub_peak, _MX_L1_SLOTS * _ceil(tm, aiv_per_aic) * l0_k)
        if path.expand_both:
            ub_peak = max(
                ub_peak,
                _ceil((_ceil(tm, aiv_per_aic) + _ceil(tn, aiv_per_aic)) * l0_k * _MX_UNPACK_UB_NIBBLES, 2),
            )
        if path.dequant or plan.epilogue or grid.mix_split_k:
            out_elem = _ceil(_BITS[mx.epilogue_quant_dtype or spec.output_dtype], 8)
            accum_slots = _MX_L1_SLOTS if path.k_groups > 1 else 1
            ub_peak = max(
                ub_peak,
                _ceil(tm, aiv_per_aic) * tn * (accum_slots * _L0C_ELEMENT_BYTES + out_elem)
                + tn * _L0C_ELEMENT_BYTES,
            )
        ub_peak = min(arch.ub_bytes, ub_peak)
    return MemoryFootprintDelta(
        workspace_peak_bytes=max(launch.op.workspace_bytes, workspace),
        l1_peak_bytes=l1_bytes, l0c_peak_bytes=l0c,
        l0a_peak_bytes=loads.l0_slots * tm * l0_k * _BITS[precision] // 8,
        l0b_peak_bytes=loads.l0_slots * tn * l0_k * _BITS[precision] // 8,
        ub_peak_bytes=ub_peak,
        l2_working_set_bytes=plan.traffic.working_set, l2_hit_bytes=int(total.l2_bytes),
        l2_miss_bytes=sum(access.miss_bytes for stage in stages for access in stage.hbm_accesses),
        hbm_read_bytes=int(total.hbm_read_bytes), hbm_write_bytes=int(total.hbm_write_bytes),
    )


class MxQuantMatrix:
    """Lower a resolved matrix ABI to a bounded sequence of resource stages."""

    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        for label in (*abi.active_feature_flags, *abi.device_kernel_expansion):
            if label.casefold().startswith("sk_") or any(
                primitive in label.casefold().replace("_", "").replace("-", "") for primitive in _DEFERRED_PRIMITIVES
            ):
                raise _capability_gap(label, f"Unsupported capability: {label} is not modeled in the current simulator")
        if (op.family != MX_QUANT_MATRIX_DESCRIPTOR.family_name
                or abi.implementation_id not in MX_QUANT_MATRIX_DESCRIPTOR.owned_implementation_ids):
            raise ValueError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}:{abi.implementation_id}")
        if not hw.microarch.present:
            raise ValueError("mx_matrix_microarchitecture_required")
        arch = hw.microarch.value
        spec = op.spec
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "device_kernel",
        ))
        if abi.implementation_id == cann_symbols.FlatQuantV2:
            return _quantizer_program(op, hw, arch, stream, capture)
        if spec.kind != "matrix":
            raise ValueError(f"mx_matrix_spec_required:{spec.kind}")
        if (min(spec.m, spec.n, spec.k, spec.padded_m, spec.tile_m, spec.tile_n, spec.tile_k) < 0
                or spec.split_k < 1 or (spec.grouped.present and spec.split_k > 1)):
            raise ValueError("mx_matrix_invalid_geometry_or_split_k")
        mx = spec.mx_quant.value_or(MxQuantEpilogueParams())
        if min(mx.l1_k_tile, mx.weight_scale_group_size, mx.activation_scale_group_size) < 0:
            raise ModelingError("mx_matrix_negative_panel_or_group")
        a = _port(op.input_ports, _ACTIVATION_PORTS)
        b = _port(op.input_ports, _WEIGHT_PORTS)
        aiv = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        weight_scale = _port(op.input_ports, _WEIGHT_SCALES)
        scale_source = (
            replace(weight_scale, scales=replace(weight_scale.scales, dtype=weight_scale.dtype, shape=weight_scale.logical_shape))
            if weight_scale is not None else b
        )
        prologue = trans_quant_param_v2_leaf_stage(op, hw, aiv, scale_source) if min(spec.m, spec.n, spec.k) else None
        native_mx = abi.implementation_id in _NATIVE_MX_IMPLS
        a_abi = _matrix_operand(spec, mx, op.input_ports, a, weight=False, native_mx=native_mx)
        b_abi = _matrix_operand(spec, mx, op.input_ports, b, weight=True, packed_scale=prologue is not None,
                                native_mx=native_mx)
        nvfp4 = bool(a_abi.aux_bytes_fixed_per_tensor or b_abi.aux_bytes_fixed_per_tensor)
        if nvfp4 and not _uses_arch35_matrix(hw):
            raise _capability_gap("NVFP4_G16", "NVFP4_G16 requires an Arch35 FP4 Cube")
        precision = "fp4_e2m1" if spec.compute_dtype.lower() in _NVFP4 else _PRECISION[spec.compute_dtype]
        if precision == "fp8_e4m3" and a_abi.scale_pair_padded and b_abi.scale_pair_padded:
            precision = "mxfp8"
        path = _Path.from_spec(spec, op, arch, a_abi, b_abi, mx)
        if path.msd:
            precision = "int4"
        elif path.expand_both:
            precision = "int8"
        elif path.widen_b and b_abi.scale_pair_padded:
            precision = "mxfp8"
        hw.native_cube_peak_tflops(precision)
        if nvfp4:
            hw.native_cube_peak_tflops("fp4_e2m1")
        if a_abi.scale_pair_padded or b_abi.scale_pair_padded:
            hw.native_cube_peak_tflops("mxfp4" if _BITS[precision] == 4 else "mxfp8")
        rows = _group_rows(spec)
        if any(row < 0 for row in rows) or sum(rows) != spec.m * spec.batch_groups:
            raise ValueError("mx_matrix_group_rows_mismatch")
        gated = (
            mx.epilogue_activation in {"swiglu", "geglu", "situ"}
            or spec.variant == "gate_up_situ_mx"
        )
        if gated and spec.n % 2:
            raise ValueError("mx_matrix_gate_requires_even_width")
        launch = _MxLaunch(
            op=op, spec=spec, hw=hw, arch=arch, mx=mx, rows=rows, precision=precision, stream=stream,
            gated=gated, a_abi=a_abi, b_abi=b_abi, activation_port=a, weight_port=b, prologue=prologue, path=path,
        )
        work, memory, stages, waves, ports, bound, tiling, floor, double_buffer = self._stages(launch)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key,
            op.source_logical_ids,
            op.family,
            abi.implementation_id,
            abi.aclnn_symbol,
            "MIX" if work.total_aiv_ops else "AIC",
            capture,
            bound,
            hw.primitive_binding.manifest_sha256,
            abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key,
            op.family,
            abi.implementation_id,
            "periodic_waves" if waves else "dag",
            work,
            lineage,
            stream,
            emitted_ports=ports,
            stages=() if waves else stages,
            tile_waves=waves,
            floor=floor,
            shipping_tiling=tiling,
            double_buffer=double_buffer,
            memory_delta=memory,
            sync_edges=() if waves else tuple(
                SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)
            ),
            useful_flops=Metric.present(((precision, 2 * spec.batch_groups * spec.m * spec.n * spec.k),)),
        )

    @staticmethod
    def _stages(launch: _MxLaunch) -> tuple[
        ResourceWorkTerms,
        MemoryFootprintDelta,
        tuple[LeafStageSpec, ...],
        tuple[TileWaveSpec, ...],
        tuple[TensorPortContract, ...],
        TheoreticalLowerBound,
        Slot[ShippingTilingSpec],
        LowerBoundFloor,
        Slot[ActiveCoreDoubleBufferSpec],
    ]:
        op, spec, hw, arch = launch.op, launch.spec, launch.hw, launch.arch
        mx, rows, precision = launch.mx, launch.rows, launch.precision
        gated, a_abi, b_abi = launch.gated, launch.a_abi, launch.b_abi
        path, prologue = launch.path, launch.prologue
        if not spec.m or not spec.n or not spec.k:
            return (
                ResourceWorkTerms(), MemoryFootprintDelta(), (), (), (),
                TheoreticalLowerBound(0, 0, 0), EMPTY_SLOT, LowerBoundFloor(), EMPTY_SLOT,
            )

        plan = _plan_mx_panels(launch)
        grid = _plan_mx_grid(launch, plan)
        reads = _plan_mx_reads(launch, plan, grid)
        loads = _plan_mx_loads(launch, plan, grid, reads)
        rank = plan.rank
        aic, aiv, k_issued = grid.aic, grid.aiv, grid.k_issued
        m_issued, n_issued, owner_waves = grid.m_issued, grid.n_issued, grid.owner_waves
        splits, wave = grid.splits, grid.wave
        l0_k, load, panel_k = loads.l0_k, loads.load, loads.panel_k
        panels = _ceil(k_issued, panel_k * splits) if splits > 1 else _ceil(k_issued, panel_k)
        l1_bytes = min(loads.l1_slots, panels) * panel_k // grid.quantum * loads.step_bytes + loads.scale_l1
        cube_caps = (PipeCapTerm("aic", wave.cube * len(aic) / arch.aic_count),)
        cube = LeafStageSpec("mmad", ResourceWorkTerms(aic_flops=((precision, grid.issued),)), caps=cube_caps,
                             placement=(PipePlacement("aic", aic),), stage_role=StageRole.CUBE_COMPUTE)
        unpack, workspace = _unpack(path, hw, arch, rank, aic, aiv, loads.left_payload, loads.right_payload, panels * owner_waves,
                                    plan.right.scales if reads.aiv_mx_scale else 0)
        activation = "situ" if gated and mx.epilogue_activation == ActivationOp.NONE.value else mx.epilogue_activation
        vector_ops = grid.active_rows * grid.output_width * (_ACTIVATION_OPS[activation] + 4 * bool(mx.epilogue_quant_dtype))
        tail, k_loop_tail, physical_fix = _publish(
            path, hw, arch, rank, spec, aic, aiv, grid.active_rows * spec.n, m_issued * n_issued, owner_waves,
            grid.output_bytes, grid.output_port, tile_n=grid.tn, write=grid.write, vector_ops=vector_ops,
            splits=splits, atomic_split_k=grid.atomic_split_k, output_balance=wave.output,
        )
        # LoadData2DMx issues one A and one B instruction, each carrying its scale.
        setup = 2 * owner_waves * hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0) / _NS_PER_MS
        if not (plan.pipelined and panels > 1):
            load = replace(load, latency_ms=setup * _ceil(k_issued, l0_k * splits))
        stages = (loads.read_stage, *unpack, load, cube, *tail)
        waves: tuple[TileWaveSpec, ...] = ()
        if plan.pipelined and panels > 1:
            continuous = path.local and splits == 1 and not plan.group and (not unpack or path.widen_b and arch.has_ub_to_l1)
            waves = matrix_panel_waves(stages, aic[0], panels, panel_k * splits, k_issued, k_loop_tail=k_loop_tail,
                                       load_setup_ms=setup, load_k=l0_k * splits,
                                       output_waves=owner_waves if continuous else 1)
            if k_loop_tail > 0 or (continuous and owner_waves > 1 and panel_k * panels == k_issued):
                waves = _fold_k_loop_waves(waves)
        if prologue is not None:
            stages = (prologue, *stages)
        total = matrix_sum_work(stages, precision)
        if physical_fix and physical_fix != total.fixpipe_bytes:
            total = replace(total, fixpipe_bytes=physical_fix)
        memory = _mx_memory(launch, plan, grid, reads, loads, stages, total, l1_bytes, workspace)
        warm_mte2_bps = reads.warm_mte2_bps
        cold_hbm_bps = loads.cold_hbm_bps
        compulsory_read = int(prologue.work.hbm_read_bytes) if prologue else 0
        compulsory_read += sum(access.logical_bytes for access in reads.auxiliary)
        for row in rows:
            payload, scales = _matrix_bytes(a_abi, row, spec.k)
            compulsory_read += (0 if plan.a_resident else payload) + (0 if reads.a_scale_ub else scales)
        payload, scales = _matrix_bytes(b_abi, spec.n, spec.k)
        per_bank = (0 if plan.b_resident else payload) + (0 if reads.b_scale_ub or prologue is not None else scales)
        compulsory_read += per_bank * sum(bool(row) for row in rows)
        bound = _bounds(total, hw, arch, read_bytes=compulsory_read, write_bytes=grid.output_bytes if grid.write else 0)
        rtt_ns = matrix_cold_read_startup_ns(hw)
        startup_ms = rtt_ns / _NS_PER_MS if total.hbm_read_bytes else 0.0
        inv_class = "mix" if total.total_aiv_ops else "cube"
        invocation_ms = next(
            (entry.floor_ms for entry in reversed(arch.invocation_floor_entries)
             if entry.invocation_class.value == inv_class),
            0.0,
        )
        if loads.elapsed_copy:
            invocation_ms = max(invocation_ms, startup_ms)
            startup_ms = 0.0
        floor = LowerBoundFloor(
            minimum_ms=max(invocation_ms, bound.l_star_us / 1000.0),
            setup_ms=startup_ms,
            provenance="hardware_invocation" if (invocation_ms or startup_ms) else "none",
        )
        double_buffer: Slot[ActiveCoreDoubleBufferSpec] = EMPTY_SLOT
        if reads.accesses and cold_hbm_bps > 0 and warm_mte2_bps > 0:
            double_buffer = Slot.of(ActiveCoreDoubleBufferSpec(
                active_cores=len(aic),
                total_cores=arch.aic_count,
                buffer_slots=_MX_L1_SLOTS,
                k_steps_per_tile=panels,
                tile_waves=owner_waves,
                dram_read_cap_bytes_per_s=cold_hbm_bps,
                mte_read_cap_bytes_per_s=warm_mte2_bps,
                first_miss_rtt_ns=rtt_ns,
            ))
        tiling = ShippingTilingSpec(grid.tm, grid.tn, panel_k, splits, len(aic), layout_a=spec.layout_a, layout_b=spec.layout_b,
                                    evidence_ref=op.abi_binding.upstream_source_ref or op.abi_binding.implementation_id)
        return total, memory, stages, waves, grid.ports, bound, Slot.of(tiling), floor, double_buffer


MX_QUANT_MATRIX_DESCRIPTOR = LeafKernelDescriptor(
    family_name="mx_quant_matrix",
    supported_spec_kinds=frozenset({"matrix", "vector_norm"}),
    owned_implementation_ids=frozenset(
        {
            *_INT8_L2_IMPLEMENTATIONS,
            "torch_npu.npu_transpose_quant_batchmatmul",
            cann_symbols.FlatQuantV2,
            "ascend_prepared_mx32_matrix",
            "ascend_w4a8_msd",
            "ascend_w4a8_msd_grouped_down",
            "grouped_gate_up_situ_mxfp4_source",
            "mxfp4_gemm",
            "mxfp8_gemm",
            "deepgemm_mx8",
            "deepgemm_mx4",
            "deepgemm_mx8w4",
        }
    ),
    kernel=MxQuantMatrix(),
    declared_feature_flags=frozenset({"activation_quant_fusion"}),
    upstream_sources=(_MX_WEIGHT_QUANTIZATION.relative_path, "DeepGEMM-Ascend"),
)
