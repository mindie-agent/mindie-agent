# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed MX matrix execution and physical traffic accounting."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import isfinite, prod
from typing import Final, Literal, Protocol, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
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
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipeName,
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
)
from mindie_agent.sim.ir.leaf_specs import (
    MatrixKernelSpec,
    MxQuantEpilogueParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    matrix_critical_tile_area,
    matrix_panel_waves,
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
TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES = frozenset({"int8", "int4"})
TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM = 38
TRANS_QUANT_PARAM_V2_INPUT_BYTES = 4
TRANS_QUANT_PARAM_V2_OUTPUT_BYTES = 8
_P15_PRIMITIVE_ID: PrimitiveId = "P15_rts_stars"
_P15_AIV_FIRST_ISSUE_METRIC = "aiv_first_issue_ns"
_P11_PRIMITIVE_ID: PrimitiveId = "P11_simt"
_P11_SIMT_OPS_METRIC = "simt_ops_per_s_per_aiv"
_P04_PRIMITIVE_ID: PrimitiveId = "P04_mte3_store"
_P04_MTE3_STORE_METRIC = "mte3_store_bytes_per_s_per_aiv"
_MS_PER_SECOND = 1e3


def _uses_arch35_matrix(hw: ResolvedHardwareEnv) -> bool:
    return hw.arch_preset == DAV_3510_PRESET or (not hw.arch_preset and hw.soc_arch == "A5")


def _positive(value: float) -> bool:
    return isfinite(value) and value > 0


def _prologue_latency_ms(
    count: int, simt_rate: float, clock_hz: float,
    first_issue_ns: float, store_bps: float,
) -> float:
    execution_rate = simt_rate if _positive(simt_rate) else clock_hz
    if not _positive(execution_rate):
        raise ModelingError(f"trans_quant_param_v2_execution_rate_required:{_P11_PRIMITIVE_ID}.{_P11_SIMT_OPS_METRIC}")
    if not _positive(first_issue_ns):
        raise ModelingError(f"trans_quant_param_v2_first_issue_required:{_P15_PRIMITIVE_ID}.{_P15_AIV_FIRST_ISSUE_METRIC}")
    if not _positive(store_bps):
        raise ModelingError(f"trans_quant_param_v2_store_rate_required:{_P04_PRIMITIVE_ID}.{_P04_MTE3_STORE_METRIC}")
    scalar_ms = count * TRANS_QUANT_PARAM_V2_SCALAR_CYCLES_PER_ELEM / execution_rate * _MS_PER_SECOND
    store_ms = count * TRANS_QUANT_PARAM_V2_OUTPUT_BYTES / store_bps * _MS_PER_SECOND
    return first_issue_ns / _NS_PER_MS + scalar_ms + store_ms


def trans_quant_param_v2_leaf_stage(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, aiv: tuple[int, ...], weight: TensorPortContract | None,
) -> LeafStageSpec | None:
    """Build the single-AIV conversion for an Arch35 per-channel FP32 scale port."""
    spec = op.spec
    if (spec.kind != "matrix" or spec.grouped.present or not _uses_arch35_matrix(hw)
            or op.abi_binding.aclnn_symbol not in {cann_symbols.QuantMatmulV5, cann_symbols.QuantBatchMatmulV3}
            or {spec.dtype_a, spec.dtype_b} - TRANS_QUANT_PARAM_V2_QUANT_OPERAND_DTYPES):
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
        hw.primitive_band(_P15_PRIMITIVE_ID, _P15_AIV_FIRST_ISSUE_METRIC).value_or(0.0),
        hw.primitive_band(_P04_PRIMITIVE_ID, _P04_MTE3_STORE_METRIC).value_or(0.0),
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
_CALLER_QUANTIZATION_METHODS = SourceRef('', '', 'vllm-ascend/quantization/methods', '')

SWIGLU_MX_AIV_UNITS: Final = 64
SWIGLU_MX_GROUP: Final = 32
SWIGLU_MX_STAGES: Final = ("load_gate_up", "swiglu_amax_ue8m0",
                          "store_payload_scale")
_MX_GROUP = 32
_MX_PAIR = 2 * _MX_GROUP
_NVFP4_GROUP = 16
_NVFP4_TENSOR_SCALE_BYTES = 4
_MX_SCALE_BYTES_PER_CYCLE = 32  # P02 LoadData scale path on MX-capable Cube.
_SWIZZLE_M, _SWIZZLE_N = 4, 8
_FRACTAL_NZ_M_ALIGN = 16
_FRACTAL_NZ_C0_BITS = 256
_DEFAULT_TILE_MN = 128
# CATLASS examples/53_ascend950_fp8_mx_matmul/fp8_mx_matmul_aswt.cpp:165-179
# and examples/54_ascend950_fp4_mx_matmul/fp4_mx_matmul_aswt.cpp use 256-wide blocks.
_MX_WIDE_TILE = 256
_MX_L1_SLOTS = 2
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
_ACTIVATION_SCALES = frozenset({"activation_scale", "activation_scales", "pertoken_scale", "x1_scale"})
_WEIGHT_SCALES = frozenset({"weight_scale", "weight_scales", "scale", "x2_scale"})
_OUTPUT_PORTS = frozenset({"output", "out", "y", "activation", "tensor", "payload"})
_OUTPUT_SCALES = frozenset({"scale", "scales", "mxscale", "activation_scales"})
_DEFERRED_PRIMITIVES = ("superkernel", "load3d", "nddma", "dcci", "updatablegraph", "sqcq")


def _ceil(value: int, unit: int) -> int:
    return (value + unit - 1) // unit


def _align(value: int, unit: int) -> int:
    return _ceil(value, unit) * unit


def _group_rows(spec: MatrixKernelSpec) -> tuple[int, ...]:
    if not spec.grouped.present:
        return (spec.m,)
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
    return payload + padding, scales


@dataclass(frozen=True, slots=True)
class _Panels:
    requests: int
    misses: int
    scales: int
    scale_misses: int = 0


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
    *, activation_copy_rate: float | None,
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
        supply = (a_bytes * nb + b_bytes * ma) * arch.aic_count / min(ma * nb, owners) / supply_rate
        if activation_copy_rate is not None and not spec.l2_weight_cache_disable:
            supply = max(supply, b_bytes * (ma - 1) / hw.l2_service_bytes_per_s)
        return max(cube, supply), supply

    sizes = (_DEFAULT_TILE_MN, _MX_WIDE_TILE)
    return min(((tm, tn) for tm in sizes for tn in sizes
                if tm * tn * _L0C_ELEMENT_BYTES <= arch.l0c_bytes), key=cost)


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
    stream_weights = bool(int8_l2_owners and max(spec.m, spec.padded_m) <= tile_m)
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
        if deepgemm
        else (1, 1)
    )
    working_set = (
        min(swizzle_m, _ceil(max(rows), tile_m)) * max_a + min(swizzle_n, n_tiles) * max_b
    )
    capacity = resolve_usable_l2_bytes(
        Slot.of(admission_memory_view) if admission_memory_view is not None else EMPTY_SLOT, die, fallback_raw_l2=RawDieL2Bytes(int(arch.l2_bytes * arch.l2_effective_fraction)),
    )
    reuse = working_set <= capacity
    a_requests = b_requests = a_misses = b_misses = a_scales = b_scales = m_tiles = 0
    a_scale_misses = b_scale_misses = 0
    for row in rows:
        if not row:
            continue
        physical_rows = row if group else max(row, spec.padded_m)
        m_count = _ceil(physical_rows, tile_m)
        m_tiles += m_count
        a_unique = _ceil(n_tiles, swizzle_n) if reuse else n_tiles
        b_unique = _ceil(m_count, swizzle_m) if reuse else m_count
        if int8_l2_owners:
            # QuantBatchMatmulV3BasicTiling::CalcTile includes C in the
            # working set and preserves a full grid before minimizing reloads.
            l2_budget = min(capacity, int(arch.l2_bytes * _QUANT_MATMUL_L2_BUDGET_FRACTION))
            a_unique, b_unique, working_set = _quant_matmul_l2_tiles(
                spec, physical_rows, tile_m, tile_n, a_abi, b_abi, l2_budget, int8_l2_owners,
            )
        elif native_tiles is not None and reuse:
            # The live A strip and entire B bank determine reuse across output
            # strips. DeepGEMM heuristics.hpp:320-342 uses the same capacity test.
            live_a = sum(_matrix_bytes(a_abi, min(physical_rows, swizzle_m * tile_m), spec.k))
            if live_a + sum(_matrix_bytes(b_abi, spec.n, spec.k)) <= capacity:
                b_unique = 1
            a_unique = 1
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
    packed_scale: bool = False, scale_name: str,
) -> tuple[DirectionalHbmAccess, ...]:
    if not panel.requests or (payload_port is not None and payload_port.onchip_ub_resident):
        return ()
    if panel.scales and (scale_port is not None or packed_scale or payload_port is not None):
        scales = _Panels(panel.scales, panel.scale_misses, 0)
        scale_name = scale_port.port_name if scale_port is not None and not packed_scale else scale_name
        scale = _read_access(rank, sector, burst, scales, copy, bypass, operand_port=Slot.of(PortName(scale_name)))
        payload = _Panels(panel.requests - panel.scales, panel.misses - panel.scale_misses, 0)
        data = _read_access(rank, sector, burst, payload, copy, bypass, operand_port=_operand_port(payload_port))
        if scale_port is None and not packed_scale:
            total = _read_access(rank, sector, burst, panel, copy, bypass, operand_port=data.operand_port)
            data = replace(data, aligned_bytes=total.aligned_bytes - scale.aligned_bytes,
                           hit_bytes=total.hit_bytes - scale.hit_bytes, miss_bytes=total.miss_bytes - scale.miss_bytes,
                           dram_service_bytes=total.dram_service_bytes - scale.dram_service_bytes)
        return (
            data, scale,
        )
    return (_read_access(rank, sector, burst, panel, copy, bypass, operand_port=_operand_port(payload_port)),)


def _aic_pipe_cap(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, pipe: Literal["mte1", "fixpipe"], cores: int,
) -> PipeCapTerm:
    metrics: tuple[str, ...]
    if pipe == "mte1":
        primitive: PrimitiveId = "P02_load_data"
        metrics = ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic")
    else:
        primitive = "P03_fixpipe"
        metrics = ("fixpipe_out_bytes_per_s_per_aic",)
    rate = arch.chip_pipe_rate(pipe, active_units=Slot.of(cores))
    for metric in metrics:
        per_core = hw.primitive_band(primitive, metric)
        if not per_core.found:
            per_core = hw.primitive_band(primitive, metric, stat="certified_upper_capacity")
        if per_core.found:
            rate = min(rate, arch.resolve_chip_rate(per_core.value, "per_aic", active_units=Slot.of(cores)))
    return PipeCapTerm(pipe, rate / 1000, rate_scope="chip_total")


def _stage_dag(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, aic: tuple[int, ...], aiv: tuple[int, ...],
    accesses: tuple[DirectionalHbmAccess, ...], cast: tuple[tuple[ComputePrecision, int], ...],
    vector: tuple[tuple[ComputePrecision, int], ...], widen_bytes: int, scale_bytes: int,
    read: ResourceWorkTerms, load: ResourceWorkTerms, cube: ResourceWorkTerms,
    publish: ResourceWorkTerms, store: ResourceWorkTerms,
    *, direct_store: DirectionalHbmAccess | None = None,
    native_stream: bool = False, int8_l2: bool = False,
    activation_copy_rate: float | None = None,
    cube_caps: tuple[PipeCapTerm, ...] = (),
) -> tuple[LeafStageSpec, ...]:
    read_caps: tuple[PipeCapTerm, ...] = ()
    if native_stream:
        if int8_l2:
            nominal = arch.hbm_read_gbps * 1e9
            dram_rate = min(nominal, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(nominal))
        else:
            dram_rate = next((rate for mode, rate in arch.service_mode_rates_per_s
                              if mode == "mte2_aic_dram"), 0.0)
        if dram_rate:
            read_caps = (PipeCapTerm("hbm_r", dram_rate / 1000, rate_scope="chip_total"),)
    if activation_copy_rate is not None:
        read_caps += (PipeCapTerm("mte2_aic", activation_copy_rate / 1000),)
    stages = [LeafStageSpec("gm_read", read, hbm_accesses=accesses, caps=read_caps,
                            placement=(PipePlacement("mte2_aic", aic),) if native_stream else ())]
    if cast:
        stages.append(LeafStageSpec(
            "unpack_weight", ResourceWorkTerms(aiv_ops_by_dtype=cast, mte3_bytes=widen_bytes),
            placement=(PipePlacement("aiv", aiv), PipePlacement("mte3", aiv)),
        ))
    stages.extend((
        LeafStageSpec("load_operands", load,
                      latency_ms=(scale_bytes * 1000 / arch.resolve_chip_rate(
                          _MX_SCALE_BYTES_PER_CYCLE * arch.clock_hz, "per_aic", active_units=Slot.of(bound_active_units) if (bound_active_units := len(aic)) is not None else Slot()
                      ) if scale_bytes else 0),
                      caps=(_aic_pipe_cap(hw, arch, "mte1", len(aic)),),
                      latency_from_first_service=True, placement=(PipePlacement("mte1", aic),)),
        LeafStageSpec("mmad", cube, caps=cube_caps, placement=(PipePlacement("aic", aic),)),
        LeafStageSpec("fixpipe", publish, placement=(PipePlacement("fixpipe", aic),),
                      caps=(_aic_pipe_cap(hw, arch, "fixpipe", len(aic)),),
                      latency_ms=(hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / _NS_PER_MS
                      if direct_store else 0,
                      hbm_accesses=(direct_store,) if direct_store else ()),
    ))
    if vector:
        stages.append(LeafStageSpec("epilogue", ResourceWorkTerms(aiv_ops_by_dtype=vector),
                                    placement=(PipePlacement("aiv", aiv),)))
    if direct_store is None:
        stages.append(LeafStageSpec("gm_write", store))
    return tuple(stages)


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
    if port is not None and port.scales.packing == "scale_offset" and not packed_scale:
        scale_bytes = port.scale_bytes // spec.n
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
    hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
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
                caps=(_aic_pipe_cap(hw, arch, "mte1", len(units)),),
            ),
            LeafStageSpec(
                f"kronecker_{name}", ResourceWorkTerms(aic_flops=((dtype, issued),)),
                placement=(PipePlacement("aic", units),),
            ),
            LeafStageSpec(
                f"publish_{name}", ResourceWorkTerms(fixpipe_bytes=input_bytes),
                placement=(PipePlacement("fixpipe", units),),
                caps=(_aic_pipe_cap(hw, arch, "fixpipe", len(units)),),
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
        rows, width, dtype, out_dtype = spec.m, spec.k, spec.dtype_a, "int4"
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
        LeafStageSpec("gm_read", ResourceWorkTerms(hbm_read_bytes=read), hbm_accesses=accesses),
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
        if min(spec.m, spec.n, spec.k) < 0 or spec.split_k != 1:
            raise ValueError("mx_matrix_invalid_geometry_or_split_k")
        mx = spec.mx_quant.value_or(MxQuantEpilogueParams())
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
        hw.native_cube_peak_tflops(precision)
        if nvfp4:
            hw.native_cube_peak_tflops("fp4_e2m1")
        if a_abi.scale_pair_padded or b_abi.scale_pair_padded:
            hw.native_cube_peak_tflops("mxfp4" if _BITS[precision] == 4 else "mxfp8")
        rows = _group_rows(spec)
        if any(row < 0 for row in rows) or sum(rows) != spec.m:
            raise ValueError("mx_matrix_group_rows_mismatch")
        gated = (
            mx.epilogue_activation in {"swiglu", "geglu", "situ"}
            or spec.variant == "gate_up_situ_mx"
        )
        if gated and spec.n % 2:
            raise ValueError("mx_matrix_gate_requires_even_width")
        work, memory, stages, waves, ports, bound = self._stages(
            op,
            spec,
            hw,
            arch,
            mx,
            rows,
            precision,
            stream,
            gated,
            a_abi,
            b_abi,
            a,
            b,
            prologue,
        )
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
            memory_delta=memory,
            sync_edges=() if waves else tuple(
                SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)
            ),
            useful_flops=Metric.present(((precision, 2 * spec.m * spec.n * spec.k),)),
        )

    def _stages(
        self,
        op: PhysicalKernelOp,
        spec: MatrixKernelSpec,
        hw: ResolvedHardwareEnv,
        arch: DieMicroarchSpec,
        mx: MxQuantEpilogueParams,
        rows: tuple[int, ...],
        precision: ComputePrecision,
        stream: StreamOverlapContract,
        gated: bool,
        a_abi: PostLoadWeightABI,
        b_abi: PostLoadWeightABI,
        activation_port: TensorPortContract | None,
        weight_port: TensorPortContract | None,
        prologue: LeafStageSpec | None,
    ) -> tuple[
        ResourceWorkTerms,
        MemoryFootprintDelta,
        tuple[LeafStageSpec, ...],
        tuple[TileWaveSpec, ...],
        tuple[TensorPortContract, ...],
        TheoreticalLowerBound,
    ]:
        if not spec.m or not spec.n or not spec.k:
            return ResourceWorkTerms(), MemoryFootprintDelta(), (), (), (), TheoreticalLowerBound(0, 0, 0)
        group = spec.grouped.value if spec.grouped.present else None
        a_resident = activation_port is not None and activation_port.onchip_ub_resident
        b_resident = weight_port is not None and weight_port.onchip_ub_resident
        deepgemm = op.abi_binding.implementation_id.startswith("deepgemm_")
        rank = op.occurrence_key[2]
        owners = stream.aic_core_partition or tuple(range(arch.aic_count))
        weight_dtype = b_abi.resident_format
        widen = mx.dequant_before_compute or (_BITS[weight_dtype] == 4 and _BITS[precision] == 8)
        epilogue = gated or mx.epilogue_activation != "none" or bool(mx.epilogue_quant_dtype)
        int8_l2 = (
            op.abi_binding.implementation_id in _INT8_L2_IMPLEMENTATIONS
            and precision == a_abi.resident_format == b_abi.resident_format == "int8"
            and hw.l2_service_bytes_per_s > 0
        )
        pipelined = (
            group is None
            and (int8_l2 or (_uses_arch35_matrix(hw) and a_abi.scale_pair_padded and b_abi.scale_pair_padded))
            and not (widen or epilogue or prologue or spec.has_bias or spec.split_k > 1)
            and not any(event.wait_stage for event in stream.wait_events)
            and not any(event.signal_stage for event in stream.signal_events)
        )
        activation_copy_rate = None
        arch22 = hw.arch_preset == DAV_2201_PRESET or (not hw.arch_preset and hw.soc_arch in {"A2", "A3"})
        if (pipelined and int8_l2 and arch22
                and not (a_resident or spec.transpose_a) and spec.transpose_b):
            per_aic = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
            if per_aic.found:
                activation_copy_rate = per_aic.value * arch.aic_count
        native_tiles = None
        if pipelined and not (spec.tile_m or spec.tile_n):
            native_tiles = _native_tiles(spec, hw, arch, spec.m, a_abi, b_abi, precision, len(owners),
                                         activation_copy_rate=activation_copy_rate)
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
        mx_cube = precision in {"mxfp4", "mxfp8"} or a_abi.scale_pair_padded or b_abi.scale_pair_padded
        sector = arch.l2_sector_bytes
        fix_width = 4 if precision in {"int4", "int8"} or spec.output_dtype == "fp32" else 2
        active_rows = spec.m if group else max(spec.m, spec.padded_m)
        output_rows = (
            max(active_rows, group.allocated_rows) if group and deepgemm else active_rows
        )
        output_width = spec.n // 2 if gated else spec.n
        output_bytes, ports, output_port = _output(spec, mx, op, output_rows, output_width)
        fix = (
            active_rows * spec.n * fix_width
            if epilogue
            else _ceil(active_rows * spec.n * _BITS[spec.output_dtype], 8)
        )
        k_issued = _align(spec.k, _MX_PAIR if mx_cube else 256 // _BITS[precision])
        m_issued = sum(_align(row, 16) for row in rows) if group else _align(output_rows, 16)
        issued = 2 * m_issued * _align(spec.n, 16) * k_issued
        aic = owners[: traffic.tile_count]
        aiv = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        widen_ops = (right.requests - right.scales) * 2 if widen else 0
        cast: tuple[tuple[ComputePrecision, int], ...] = (
            ((_weight_widen_precision(weight_dtype), widen_ops),) if widen_ops else ()
        )
        activation = (
            "situ" if gated and mx.epilogue_activation == "none" else mx.epilogue_activation
        )
        vector_ops = active_rows * output_width * _ACTIVATION_OPS[activation]
        if mx.epilogue_quant_dtype:
            # Abs, max reduction, scale selection, multiplication and conversion per output block.
            vector_ops += 4 * active_rows * output_width
        vector: tuple[tuple[ComputePrecision, int], ...] = (("fp32", vector_ops),) if vector_ops else ()
        weight_copy: PipeName = "mte2_aiv" if widen else "mte2_aic"
        burst = arch.hbm_burst_granule_bytes
        activation_reads = _panel_reads(
            rank, sector, burst, left, "mte2_aic", False,
            activation_port, _port(op.input_ports, _ACTIVATION_SCALES), scale_name="scale_a",
        )
        weight_reads = _panel_reads(
            rank, sector, burst, right, weight_copy, spec.l2_weight_cache_disable,
            weight_port, _port(op.input_ports, _WEIGHT_SCALES), scale_name="scale_b", packed_scale=prologue is not None,
        )
        accesses = activation_reads + weight_reads
        read = sum(int(access.dram_service_bytes) for access in accesses)
        hit = sum(access.hit_bytes for access in accesses)
        write = (
            _align(output_bytes, arch.hbm_burst_granule_bytes)
            if any(not port.onchip_ub_resident for port in ports)
            else 0
        )
        # Fixpipe accounts for the L0C publication even when the AIV consumes it locally.
        widened_bytes = widen_ops + right.scales if widen else 0
        move = left.requests + (widened_bytes if widen else right.requests)
        store = ResourceWorkTerms(
            mte3_bytes=output_bytes if epilogue and write else 0, hbm_write_bytes=write
        )
        read_work = ResourceWorkTerms(hbm_read_bytes=read)
        stage_accesses = accesses
        if pipelined and activation_copy_rate is not None:
            activation_copy_rate *= len(aic) / arch.aic_count
            # The measured Arch22 MTE2 rate already services contiguous A hits.
            # B's transposed refills still consume shared L2 service.
            read_work = replace(read_work, mte2_aic_bytes=sum(access.aligned_bytes for access in accesses))
            stage_accesses = tuple(replace(access, l2_hits_on_copy_pipe=True) for access in activation_reads) + weight_reads
        load = ResourceWorkTerms(mte1_bytes=move)
        cube = ResourceWorkTerms(aic_flops=((precision, issued),))
        publish = ResourceWorkTerms(fixpipe_bytes=fix)
        mx_scale_bytes = (
            left.scales * a_abi.scale_pair_padded + right.scales * b_abi.scale_pair_padded
        )
        cube_caps: tuple[PipeCapTerm, ...] = ()
        panel_k = l1_bytes = 0
        if pipelined:
            default_m, default_n = native_tiles or (_DEFAULT_TILE_MN, _DEFAULT_TILE_MN)
            tm = _align(min(output_rows, spec.tile_m or default_m), _FRACTAL_NZ_M_ALIGN)
            tn = _align(min(spec.n, spec.tile_n or default_n), _FRACTAL_NZ_M_ALIGN)
            critical = matrix_critical_tile_area(output_rows, spec.n, tm, tn, len(aic))
            cube_caps = (PipeCapTerm("aic", m_issued * _align(spec.n, 16) / (arch.aic_count * critical)),)
            # Size two L1 buffers on the operand's native K alignment.
            quantum = _MX_PAIR if mx_cube else _FRACTAL_NZ_C0_BITS // _BITS[precision]
            step_bytes = sum(sum(_matrix_bytes(abi, extent, quantum))
                             for abi, extent in ((a_abi, tm), (b_abi, tn)))
            resident_k = arch.l1_bytes // (_MX_L1_SLOTS * step_bytes) * quantum
            requested_k = spec.tile_k or _MX_MTE1_BYTES_PER_CYCLE * 8 // _BITS[precision]
            panel_k = min(_align(requested_k, quantum), resident_k, k_issued)
            l1_bytes = min(_MX_L1_SLOTS, _ceil(k_issued, panel_k)) * panel_k // quantum * step_bytes if panel_k else 0
        direct_store = (
            DirectionalHbmAccess(rank, "write", output_bytes, write, 0, write, burst, write, "fixpipe",
                                 operand_port=output_port)
            if pipelined and write else None
        )
        stages = _stage_dag(hw, arch, aic, aiv, stage_accesses, cast, vector, widened_bytes,
                            mx_scale_bytes, read_work, load, cube, publish, store, direct_store=direct_store,
                            native_stream=pipelined, int8_l2=int8_l2, cube_caps=cube_caps,
                            activation_copy_rate=activation_copy_rate if pipelined else None)
        waves: tuple[TileWaveSpec, ...] = ()
        if 0 < panel_k < k_issued:
            # DeepGEMM fp8_gemm.hpp:163-224 and CATLASS block_mmad_mx_preload_tla.hpp:282-320
            # issue payload and E8M0 refills ahead of the MMA that consumes them.
            waves = matrix_panel_waves(stages, aic[0], _ceil(k_issued, panel_k), panel_k, k_issued)
        prologue_work = prologue.work if prologue is not None else ResourceWorkTerms()
        if prologue is not None:
            stages = (prologue, *stages)
            read += int(prologue_work.hbm_read_bytes)
            write += int(prologue_work.hbm_write_bytes)
        total = ResourceWorkTerms(
            aic_flops=cube.aic_flops,
            aiv_ops_by_dtype=cast + vector,
            mte1_bytes=move,
            mte2_aic_bytes=sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aic"
            ),
            mte2_aiv_bytes=sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aiv"
            ),
            mte3_bytes=store.mte3_bytes + widened_bytes + prologue_work.mte3_bytes,
            fixpipe_bytes=fix,
            hbm_read_bytes=read,
            hbm_write_bytes=write,
            l2_bytes=hit,
        )
        memory = MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes,
            l1_peak_bytes=l1_bytes,
            l2_working_set_bytes=traffic.working_set,
            l2_hit_bytes=hit,
            l2_miss_bytes=sum(access.miss_bytes for access in accesses) + int(prologue_work.hbm_read_bytes),
            hbm_read_bytes=read,
            hbm_write_bytes=write,
        )
        compulsory_read = int(prologue_work.hbm_read_bytes)
        if not a_resident:
            for row in rows if group else (active_rows,):
                payload, scales = _matrix_bytes(a_abi, row, spec.k)
                compulsory_read += payload + scales
        if not b_resident:
            payload, scales = _matrix_bytes(b_abi, spec.n, spec.k)
            compulsory_read += (payload + (scales if prologue is None else 0)) * sum(bool(row) for row in rows)
        bound = _bounds(total, hw, arch, read_bytes=compulsory_read, write_bytes=output_bytes if write else 0)
        return total, memory, stages, waves, ports, bound


def _weight_widen_precision(dtype: str) -> ComputePrecision:
    if dtype in _MX_DTYPES or dtype.startswith("fp"):
        return "fp16"
    return "int8"


MX_QUANT_MATRIX_DESCRIPTOR = LeafKernelDescriptor(
    family_name="mx_quant_matrix",
    supported_spec_kinds=frozenset({"matrix", "vector_norm"}),
    owned_implementation_ids=frozenset(
        {
            *_INT8_L2_IMPLEMENTATIONS,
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
    upstream_sources=(_CALLER_QUANTIZATION_METHODS.relative_path, "DeepGEMM-Ascend"),
)
