# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense Ascend GEMM and SplitK from typed geometry and hardware primitives.

[Role] Convert dense input, scale and output contracts into an ordered matrix program.
[Invariants] Crop the output on store and charge full issued Cube fractals to their owners.
[Timeouts & Locks] Bounded arithmetic without locks.
[Side-Effect Policy] Build immutable physical schedules and memory bounds.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import pairwise
from math import ceil, gcd
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import DieMicroarchSpec, PrimitiveId, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ActiveCoreDoubleBufferSpec,
    BufferAllocation,
    ComputePrecision,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    ShippingTilingSpec,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec, MxQuantEpilogueParams
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_enums import (
    ActivationOp,
    DeviceArch,
    DTypeAlias,
    NativeImplementation,
    OperandName,
    PhysicalLayout,
    ScalePacking,
    TileFeature,
    TransferPipe,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

_FRACTAL = 16
_SLOTS = 2
_ACCUMULATOR_BYTES = 4
_DEFAULT_TILE_MN = 128
_ARCH22_FULL_A_B_SECTORS = 2
_A5_DENSE_BLOCK_CAP = 256
_DEEPGEMM_BLOCK_CAP = 512
_SWIZZLE_M = 4
_A5_MTE1_BYTES_PER_CYCLE = 256
_A5_SLENDER_N_QUANTUM = 2 * _FRACTAL
_OUTPUT_STRIP_FULL_N = _SLOTS * _DEFAULT_TILE_MN
_OUTPUT_STRIP_MAX_N = _SLOTS * _OUTPUT_STRIP_FULL_N
_FLOPS_PER_TFLOP = 1e12
_DENSE_MATMUL_IMPLEMENTATIONS = frozenset({cann_symbols.Matmul, cann_symbols.Mm, cann_symbols.MatmulWeightNz})
_MX_GROUP = 32
_MX_SCALE_BYTES_PER_CYCLE = 64
_PARALLEL_SCALE_BYTES_PER_CYCLE = 32
_FP4_K_OUTER_BYTES_PER_CYCLE = 128
_ARCH35_SPLIT_K_MIN = 4096
_ARCH22_SINGLE_K = 384
_ARCH22_SMALL_MN = 64
_ARCH22_FP32_SPLIT_K_MIN = 6144
_ARCH22_TN_MN = 256
_ARCH22_TN_K_MIN = 1000
_ARCH22_TN_K_MAX = 4608
_ARCH22_SPLIT_K_LARGE = 27392
_FIXPIPE_N_ALIGN = 32
_FIXPIPE_UNALIGNED_SHARE = 0.25 / 0.80
_FIXPIPE_ATOMIC_ADD_DTYPES = frozenset({"fp32", "float32", "fp16", "float16", "bf16", "bfloat16"})
_NS_PER_MS = 1e6
_BMM_SPLIT_N_BYTES = 256
_WEIGHT_FIX_ALIGN = 64
_WEIGHT_FIX_MAX_M = 96
_WEIGHT_ANTIQ_OPS = 5
_WEIGHT_RING_SLOTS = 4
_E8M0 = frozenset({"e8m0", "fp8_e8m0", "ue8m0"})
_NZ = frozenset({"NZ", "FRACTAL_NZ", "INT8NZ"})
_PRECISIONS: tuple[ComputePrecision, ...] = (
    "bf16", "fp16", "fp32", "hf32", "int8", "int4", "fp8_e4m3", "fp8_e5m2",
    "hifloat8", "mxfp8", "mxfp4", "fp4_e2m1",
)
_MX_SCALE_FORMAT = QuantFormatSpec("mxfp", 4, 8, scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=8,
                                  group_shape=(1, _MX_GROUP), scale_pack_multiple=2)
_NVFP4_SCALE_FORMAT = QuantFormatSpec("nvfp4", 4, 4, scale_dtype=DTypeCode.FP8_E4M3, scale_elem_bits=8,
                                     group_shape=(1, 16), second_level_scale_bits=32)
_ALIASES = MappingProxyType({
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "w8a8": "int8",
    "w4a8": "int8", "fp8": "fp8_e4m3", "fp8_e4m3fn": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3", "float8_e5m2": "fp8_e5m2", "hif8": "hifloat8",
    "mx_fp8": "mxfp8", "mxfp8_e4m3": "mxfp8", "mx_fp4": "mxfp4", "mxfp4_e2m1": "mxfp4",
})


TOLERANCE = 1e-12
_ABSENT_SLOT_DTYPES = frozenset(("", "none", "undefined", "null", "absent", "not_present"))


@dataclass(frozen=True, slots=True)
class _TypedScaleStorage:
    row_scale_bytes: float
    column_scale_bytes: float
    row_shape: tuple[int, ...]
    column_shape: tuple[int, ...]
    weight_scale_format: str
    activation_scale_format: str


_TYPED_DTYPE_MAP = MappingProxyType({"float": "fp32", "float32": "fp32", "single": "fp32", "bfloat16": "bf16", "half": "fp16", "float16": "fp16"})


def _normalize_typed_dtype(value: str) -> str:
    key = value.strip().lower().replace("-", "_").removeprefix("dt_")
    mapped = _TYPED_DTYPE_MAP.get(key)
    return key if mapped is None else mapped


def _node_compute_dtype(node: LogicalOpNode) -> str:
    q = node.quant
    return (
        q.compute_format.text_or("") or q.compute_dtype.text_or("") or q.activation_format.text_or("")
        or q.weight_format.text_or("") or (node.logical_inputs[0].dtype.value if node.logical_inputs else "")
        or (node.logical_outputs[0].dtype.value if node.logical_outputs else "")
    )


def _native_scale_ports(node: LogicalOpNode) -> tuple[TensorGeometry | None, TensorGeometry | None]:
    native = node.execution.lowering.native_call
    if not native.present:
        return None, None
    ports = {item.port.value.strip().lower(): item for item in native.value.inputs}
    offset = ports.get("offset")
    if offset is not None and (offset.shape.present or (offset.dtype.present and offset.dtype.value.value not in _ABSENT_SLOT_DTYPES)):
        raise ModelingError("matrix_epilogue_typed_scale_offset_not_supported")
    return ports.get("pertoken_scale") or ports.get("activation_scale"), ports.get("scale") or ports.get("weight_scale")


def _matrix_epilogue_dims(node: LogicalOpNode) -> tuple[int, int, int, int]:
    """Resolve ``(batch, m, n, k)`` strictly from typed matrix contracts and ports."""
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return 1, geo.m, geo.n, geo.k
    matrix = node.execution.matrix
    if matrix.present and matrix.value.matrix_shape.present and len(matrix.value.matrix_shape.value) == 3:
        m, n, k = matrix.value.matrix_shape.value
        return 1, m, n, k
    out_shape = (
        node.ports.tensor_outputs[0].shape.value if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present
        else node.ports.output_layout.value.shape.value if node.ports.output_layout.present and node.ports.output_layout.value.shape.present
        else node.logical_outputs[0].shape if node.logical_outputs and node.logical_outputs[0].shape
        else node.ports.output_shape.value_or(())
    )
    in_k = 0
    for port in node.ports.tensor_inputs:
        if port.shape.present and port.shape.value:
            dims = port.shape.value
            if port.port.value == "weight" and len(dims) >= 2:
                in_k = dims[-1] if (matrix.value.b_transposed.value_or(True) if matrix.present else True) else dims[-2]
            elif in_k == 0:
                in_k = dims[-1]
    if in_k == 0 and node.logical_inputs and node.logical_inputs[0].shape:
        in_k = node.logical_inputs[0].shape[-1]
    return (1, math.prod(out_shape[:-1]), out_shape[-1], in_k) if len(out_shape) >= 2 else (1, 0, 0, in_k)


def _typed_scale_storage(node: LogicalOpNode) -> _TypedScaleStorage | None:
    """Resolve W8A8 scale storage from the named native operand slots."""
    if _node_compute_dtype(node).strip().lower() not in {"int8", "w8a8"}:
        return None
    activation, weight = _native_scale_ports(node)
    if activation is None or weight is None or not activation.dtype.present or not weight.dtype.present:
        return None
    act_fmt, weight_fmt = _normalize_typed_dtype(activation.dtype.value.value), _normalize_typed_dtype(weight.dtype.value.value)
    if act_fmt in _ABSENT_SLOT_DTYPES or weight_fmt in _ABSENT_SLOT_DTYPES:
        return None
    try:
        weight_bytes, activation_bytes = dtype_bytes(weight_fmt), dtype_bytes(act_fmt)
    except ModelingError as exc:
        raise ModelingError(f"matrix_epilogue_typed_scale_dtype_unsupported:{weight_fmt},{act_fmt}") from exc
    _, m, n, _ = _matrix_epilogue_dims(node)
    groups = node.execution.lowering.matrix_groups.value_or(1) or 1
    row_shape, col_shape = activation.shape.value_or((m,)), weight.shape.value_or((groups * n,))
    if m < 0 or n < 0 or groups < 1 or any(type(dim) is not int or dim < 0 for dim in (*row_shape, *col_shape)):
        raise ModelingError("matrix_epilogue_typed_scale_geometry_invalid")
    return _TypedScaleStorage(
        float(math.prod(row_shape) * activation_bytes), float(math.prod(col_shape) * weight_bytes),
        row_shape, col_shape, weight_fmt, act_fmt,
    )


def weight_scale_shape(op: LogicalOpNode, columns: int) -> tuple[int, ...]:
    """Resolve the scale extent from the native operand or declared weight banks."""
    typed = _typed_scale_storage(op)
    if typed is not None:
        return typed.column_shape
    _, weight = _native_scale_ports(op)
    if weight is not None and weight.shape.value_or(()):
        return weight.shape.value
    groups = max(1, op.execution.lowering.matrix_groups.value_or(1))
    return op.quant.weight_scale_shape.value_or(()) or (groups, columns)


def _scale_bytes_match(actual: Slot[float], expected: float) -> bool:
    return actual.present and math.isclose(actual.value, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE)


def _runtime_scale_matches(quant: OpQuantContract, typed: _TypedScaleStorage, declared: MatrixEpilogue) -> bool:
    return (
        _scale_bytes_match(Slot.of(declared.row_scale_bytes), typed.row_scale_bytes)
        and _scale_bytes_match(Slot.of(declared.column_scale_bytes), typed.column_scale_bytes)
        and _normalize_typed_dtype(quant.activation_scale_format.text_or()) == typed.activation_scale_format
        and _scale_bytes_match(quant.activation_scale_bytes, typed.row_scale_bytes)
        and _normalize_typed_dtype(quant.weight_scale_format.text_or()) == typed.weight_scale_format
        and _scale_bytes_match(quant.weight_scale_bytes, dtype_bytes(typed.weight_scale_format))
        and quant.int8_weight_metadata.value_or("scale_offset") == "scale_only"
        and quant.activation_scale_shape == Slot.of(typed.row_shape)
        and quant.weight_scale_shape == Slot.of(typed.column_shape)
    )


def _check_producer_scale(producer: Slot[OpQuantContract], typed: _TypedScaleStorage) -> None:
    """A bound producer is authoritative for its own output representation."""
    if not producer.present:
        return
    quant = producer.value
    fmt, shape, size = quant.activation_scale_format.text_or(), quant.activation_scale_shape, quant.activation_scale_bytes
    if not fmt and not shape.present and not size.present:
        return
    if (_normalize_typed_dtype(fmt) != typed.activation_scale_format
            or not _scale_bytes_match(size, typed.row_scale_bytes)
            or shape.value_or(typed.row_shape) != typed.row_shape):
        raise ModelingError(
            f"matrix_epilogue_producer_scale_conflict:producer={fmt}/{shape}/{size}:"
            f"typed={typed.activation_scale_format}/{typed.row_shape}/{typed.row_scale_bytes}"
        )


@dataclass(frozen=True, slots=True)
class MatrixEpilogue:
    row_scale_bytes: float = 0
    column_scale_bytes: float = 0
    operations_per_output: float = 0
    row_scale_broadcast: bool = False
    column_scale_broadcast: bool = False

    @classmethod
    def from_op(cls, op: LogicalOpNode, *, producer: Slot[OpQuantContract] = EMPTY_SLOT) -> MatrixEpilogue:
        epilogue = op.quant.matrix_epilogue
        if not epilogue.present:
            return cls()
        declared = epilogue.value
        row_bytes, col_bytes, ops_per_out = declared.row_scale_bytes, declared.column_scale_bytes, declared.operations_per_output
        if any(not math.isfinite(value) or value < 0.0 for value in (row_bytes, col_bytes, ops_per_out)):
            raise ModelingError("matrix_epilogue_work_must_be_finite_nonnegative")
        if not ops_per_out:
            raise ModelingError("row_column_scale_requires_positive_output_work")
        _, m, n, _ = _matrix_epilogue_dims(op)
        if m < 0 or n < 0:
            raise ModelingError("matrix_epilogue_requires_nonnegative_shape")
        groups = max(1, op.execution.lowering.matrix_groups.value_or(1))
        result = cls(
            row_bytes, col_bytes, ops_per_out,
            row_scale_broadcast=declared.row_scale_broadcast or (
                row_bytes > 0 and m > 1 and math.prod(op.quant.activation_scale_shape.value_or((0,))) == 1
            ),
            column_scale_broadcast=declared.column_scale_broadcast or (
                col_bytes > 0 and groups * n > 1 and math.prod(op.quant.weight_scale_shape.value_or((0,))) == 1
            ),
        )
        typed = _typed_scale_storage(op)
        if typed is not None:
            _check_producer_scale(producer, typed)
            if not _runtime_scale_matches(op.quant, typed, result):
                raise ModelingError(
                    f"matrix_epilogue_typed_scale_representation_mismatch:declared={row_bytes}/{col_bytes}:"
                    f"typed={typed.row_scale_bytes}/{typed.column_scale_bytes}:"
                    f"row={op.quant.activation_scale_format}/{op.quant.activation_scale_bytes}"
                )
        return result

    def operands(self, op: LogicalOpNode) -> tuple[float, float]:
        weight = op.quant.packed_weight_bytes.value_or(0)
        batch, m, _, k = _matrix_epilogue_dims(op)
        if self.column_scale_bytes > weight or m < 0 or k < 0 or batch < 0:
            raise ModelingError("matrix_epilogue_scales_exceed_declared_inputs")
        act_dtype = op.quant.activation_format.value.value if op.quant.activation_format.present else _node_compute_dtype(op)
        return float(_packed(batch * m * k, _bits(act_dtype))), float(max(0.0, weight - self.column_scale_bytes))

    def scales(self, a: int, b: int, m: int, n: int, groups: int, *,
               reuse_inputs: bool, reuse_weights: bool) -> tuple[float, float]:
        row = (self.row_scale_bytes if a > 0 else 0.0) if self.row_scale_broadcast else self.row_scale_bytes * a / m
        column = (self.column_scale_bytes if b > 0 else 0.0) if self.column_scale_broadcast else self.column_scale_bytes * b / (n * groups)
        fraction = a * b / (m * n)
        hbm = (self.row_scale_bytes * fraction if reuse_inputs else row) + (self.column_scale_bytes * fraction if reuse_weights else column)
        return row + column, hbm


def _ceil(value: int, width: int) -> int:
    return (value + width - 1) // width


def _align(value: int, width: int) -> int:
    return _ceil(value, width) * width


def _bits(dtype: str) -> int:
    dtype = _ALIASES.get(dtype, dtype)
    if dtype in {"mxfp4", "nvfp4", "nv_fp4"}:
        return 4
    if dtype == "mxfp8":
        return 8
    return int(8 * dtype_bytes(dtype))


def _packed(elements: int, bits: int) -> int:
    return _ceil(elements * bits, 8)


def _sizes(size: int, tile: int) -> tuple[tuple[int, int], ...]:
    count, tail = divmod(size, tile)
    return tuple((width, repeats) for width, repeats in ((tile, count), (tail, bool(tail))) if repeats)


def _floor_sum(rows: int, stride: int, offset: int, granule: int) -> int:
    """Sum the sector indices of arithmetic-progression row addresses."""
    result = 0
    while True:
        step, stride = divmod(stride, granule)
        base, offset = divmod(offset, granule)
        result += rows * base + rows * (rows - 1) // 2 * step
        extent = rows * stride + offset
        if extent < granule:
            return result
        rows, offset = divmod(extent, granule)
        granule, stride = stride, granule


def _rectangle(rows: int, width: int, stride: int, offset: int, granule: int) -> int:
    end = offset + width + granule - 1
    sectors = _floor_sum(rows, stride, end, granule) - _floor_sum(rows, stride, offset, granule)
    if stride - width < granule:
        sectors -= _floor_sum(rows - 1, stride, end, granule) - _floor_sum(rows - 1, stride, offset + stride, granule)
    return sectors * granule


def _address_classes(size: int, tile: int, step: int, granule: int) -> Iterator[tuple[int, int, int]]:
    count, tail = divmod(size, tile)
    period = granule // gcd(step, granule)
    for start in range(min(count, period)):
        yield tile, start * step % granule, _ceil(count - start, period)
    if tail:
        yield tail, count * step % granule, 1


@dataclass(frozen=True, slots=True)
class _Operand:
    rows: int
    cols: int
    bits: int
    tile_rows: int
    tile_cols: int

    def transfers(self, granule: int) -> int:
        """Sector union per 2D DMA, folded by the periodic starting address."""
        stride = _packed(self.cols, self.bits)
        return sum(
            row_count * col_count * _rectangle(rows, _packed(cols, self.bits), stride, r + c, granule)
            for rows, r, row_count in _address_classes(self.rows, self.tile_rows, self.tile_rows * stride, granule)
            for cols, c, col_count in _address_classes(
                self.cols, self.tile_cols, _packed(self.tile_cols, self.bits), granule,
            )
        )

    @property
    def logical_bytes(self) -> int:
        return self.rows * _packed(self.cols, self.bits)


def _operand(rows: int, cols: int, tr: int, tc: int, bits: int, nz: bool, transpose: bool) -> _Operand:
    if transpose:
        rows, cols, tr, tc = cols, rows, tc, tr
    if nz:
        # A physical NZ panel is a run of 32-byte C0 rows, grouped by the C1 axis.
        c0 = 256 // bits
        return _Operand(_ceil(cols, c0), _align(rows, _FRACTAL) * c0, bits,
                        max(1, _ceil(tc, c0)), _align(tr, _FRACTAL) * c0)
    return _Operand(rows, cols, bits, tr, tc)


def _panel_k(request: int, quantum: int, bytes_per_quantum: int, capacity: int) -> int:
    return min(_align(request, quantum), capacity // bytes_per_quantum * quantum)


def _mx_encoded(dtype: str, scale_format: str) -> bool:
    if dtype in _ALIASES:
        dtype = _ALIASES[dtype]
    return dtype.startswith("mxfp") or scale_format.lower() in _E8M0


def _scale_bytes(rows: int, k: int, dtype: str, port: TensorPortContract | None, *, mx: bool = False) -> int:
    if port is not None and port.scale_bytes:
        return port.scale_bytes
    if dtype in {"nvfp4", "nv_fp4"}:
        return _NVFP4_SCALE_FORMAT.physical_bytes((rows, k))[1]
    if mx or _ALIASES.get(dtype, dtype) in {"mxfp4", "mxfp8"}:
        return _MX_SCALE_FORMAT.physical_bytes((rows, k))[1]
    return 0


def layout_producer(layout: str, port: TensorPortContract | None) -> Literal[
    "offline_prepack", "mte2_nd2nz_on_copy", "explicit_transdata_op"
]:
    if layout in _NZ and port is not None:
        if port.storage_format not in _NZ:
            return "mte2_nd2nz_on_copy"
        if port.producer_kind == "transdata":
            return "explicit_transdata_op"
    return "offline_prepack"


def l0c_to_ub_legal(
    *, tile_m: int, tile_n: int, output_dtype: str, output_tile_ub_bytes: int,
    available_ub_bytes: int, split_k: int, paired_mix: bool, inline_gm_post_ops: int,
) -> bool:
    """Check the A5 NZ2DN MMA-to-vector transfer contract."""
    return (
        tile_m > 0 and tile_n > 0 and tile_m % 2 == 0 and tile_m * _bits(output_dtype) % (32 * 8) == 0
        and tile_n % 32 == 0 and 0 < output_tile_ub_bytes <= available_ub_bytes
        and split_k == 1 and paired_mix and inline_gm_post_ops == 0
    )


def fixpipe_transfer_rate(in_bytes: float, out_bytes: float, in_rate: float, out_rate: float) -> float:
    """Express max(input service, output service) as an output-byte service rate."""
    return min(out_rate, in_rate * out_bytes / in_bytes) if in_bytes else out_rate


def matrix_fixpipe_terms(hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, cores: int, *,
                   in_bytes: int, out_bytes: int, local: bool = False) -> tuple[PipeCapTerm, float]:
    nominal = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(cores))
    output_rate = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
    output_bps = min(nominal, output_rate.value * cores) if output_rate.found else nominal
    input_rate = hw.primitive_band("P03_fixpipe", "fixpipe_in_bytes_per_s_per_aic")
    input_bps = input_rate.value * cores if input_rate.found else 2 * output_bps
    # 32-bit L0C->UB passthrough is not narrowed 2:1 to 16-bit GM output.
    out_ceiling = min(nominal, input_bps) if local else output_bps
    rate = fixpipe_transfer_rate(in_bytes, out_bytes, input_bps, out_ceiling)
    return PipeCapTerm("fixpipe", rate / 1000), hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0.0) / 1e6


@dataclass(frozen=True, slots=True)
class _Tile:
    m: int
    n: int
    k: int
    a: int
    b: int
    l1: int
    c: int
    quantum: int
    output_parts: int = 1


def _tile(spec: MatrixKernelSpec, arch: DieMicroarchSpec, rows: int, a: int, b: int,
          mx_a: bool, mx_b: bool, dequant_b: bool, *, sector_aligned_owners: int = 0,
          full_a: bool = False) -> _Tile:
    # Each MMAD consumes complete 32-byte K fractals. MX scale pairs span 64 K elements.
    quantum = max(256 // a, 256 // b, 2 * _MX_GROUP if mx_a or mx_b else 1)
    a_row = _packed(quantum, a) + (2 * _ceil(quantum, 64) if mx_a else 0)
    b_row = _packed(quantum, b) + (2 * _ceil(quantum, 64) if mx_b else 0)
    max_m = arch.l0a_bytes // (_SLOTS * a_row * _FRACTAL) * _FRACTAL
    max_n = arch.l0b_bytes // (_SLOTS * b_row * _FRACTAL) * _FRACTAL
    if not max_m or not max_n:
        raise ValueError("matrix_onchip_capacity_cannot_hold_one_k_fractal")
    tm = min(max_m, _align(min(rows, spec.tile_m or _DEFAULT_TILE_MN), _FRACTAL))
    tn = min(max_n, _align(min(spec.n, spec.tile_n or _DEFAULT_TILE_MN), _FRACTAL))
    while tm * tn * _ACCUMULATOR_BYTES > arch.l0c_bytes:
        if tm >= tn:
            tm = _align(tm // 2, _FRACTAL)
        else:
            tn = _align(tn // 2, _FRACTAL)
        if tm == tn == _FRACTAL and tm * tn * _ACCUMULATOR_BYTES > arch.l0c_bytes:
            raise ValueError("matrix_l0c_cannot_hold_one_fractal")
    sector_k = _align(arch.l2_sector_bytes * 8 // min(a, b), quantum) if sector_aligned_owners else 0
    if sector_k and not (spec.tile_m or spec.tile_n):
        wide_m = min(2 * tm, _align(rows, _FRACTAL))
        wide_n = min(2 * tn, _align(spec.n, _FRACTAL))
        active = min(sector_aligned_owners, _ceil(rows, tm) * _ceil(spec.n, tn))
        # A wider output tile reuses the opposing panel in L1.
        def panel_bytes(shape: tuple[int, int]) -> int:
            m, n = shape
            return rows * a_row * _ceil(spec.n, n) + spec.n * b_row * _ceil(rows, m)

        def widened_l1_bytes(m: int, n: int) -> int:
            sector_fractals = sector_k // quantum
            if full_a and spec.k > sector_k:
                a_fractals = _ceil(spec.k, quantum)
                b_fractals = min(a_fractals, _ARCH22_FULL_A_B_SECTORS * sector_fractals)
                return m * a_row * a_fractals + _SLOTS * n * b_row * b_fractals
            return _SLOTS * (m * a_row + n * b_row) * sector_fractals

        tm, tn = min(
            ((m, n) for m, n in ((tm, tn), (wide_m, tn), (tm, wide_n))
             if m <= max_m and n <= max_n and m * n * _ACCUMULATOR_BYTES <= arch.l0c_bytes
             and _ceil(rows, m) * _ceil(spec.n, n) >= active
             and ((m, n) == (tm, tn) or widened_l1_bytes(m, n) <= arch.l1_bytes)),
            key=panel_bytes,
        )
    aq, bq = tm * a_row, tn * b_row
    # Mixed-B decoding holds the incoming packed panel and the expanded Cube panel in L1.
    l1q = aq + bq + (_packed(tn * quantum, 4) if dequant_b else 0)
    tk = min(
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * aq, arch.l0a_bytes),
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * bq, arch.l0b_bytes),
        _panel_k(min(spec.k, spec.tile_k or 128), quantum, _SLOTS * l1q, arch.l1_bytes),
    )
    if not tk:
        raise ValueError("matrix_onchip_capacity_cannot_hold_one_k_fractal")
    panels = _SLOTS * (tk // quantum)
    # L1 fetches a whole row sector while L0 consumes smaller K slices.
    l1_k = tk
    if _SLOTS * l1q * (sector_k // quantum) <= arch.l1_bytes:
        l1_k = max(l1_k, min(_align(spec.k, quantum), sector_k))
    return _Tile(tm, tn, l1_k, panels * aq, panels * bq, _SLOTS * (l1_k // quantum) * l1q, tm * tn * _ACCUMULATOR_BYTES, quantum)


def matrix_critical_tile_area(rows: int, cols: int, tm: int, tn: int, owners: int) -> int:
    """Bound the busiest owner after the M and N edge tiles shrink."""
    ma, nb = _ceil(rows, tm), _ceil(cols, tn)
    tail_m, tail_n = _align(rows - (ma - 1) * tm, _FRACTAL), _align(cols - (nb - 1) * tn, _FRACTAL)
    if tail_m == tm and tail_n == tn:
        return _ceil(ma * nb, owners) * tm * tn
    loads, period = [0] * owners, owners // gcd(owners, nb)
    for row, height, repeats in (*((r, tm, _ceil(ma - 1 - r, period)) for r in range(min(period, ma - 1))), (ma - 1, tail_m, 1)):
        for owner in range(owners):
            offset = (owner - row * nb) % owners
            full = _ceil(max(0, nb - 1 - offset), owners)
            loads[owner] += repeats * height * (full * tn + (tail_n if offset == (nb - 1) % owners else 0))
    return max(loads)


@dataclass(frozen=True, slots=True)
class MatrixWave:
    """Critical-owner rates relative to the active (not installed) core set."""

    waves: int
    cube: float
    operands: float
    output: float
    copy: float
    l0_fractions: tuple[tuple[float, float], ...]  # owner shares of A and B, respectively


def matrix_wave(
    rows: tuple[int, ...], cols: int, tm: int, tn: int, owners: int, k_fractals: int,
    splits: int, *, a_bits: int, b_bits: int, msd: bool = False,
) -> MatrixWave:
    """Cyclic (bank, M, N, split) assignment, including ragged K and independent BMM tails.

    For a full rectangle this reduces to jobs / (owners * ceil(jobs / owners)).
    At an edge the longest MMAD, LoadData and Fixpipe paths need not coincide.
    Count only one period of identical rows/columns, even for very large grids.
    """
    if (min(tm, tn, owners, cols, splits, a_bits, b_bits) <= 0 or k_fractals < splits
            or not any(rows) or min(rows) < 0 or tm % _FRACTAL or tn % _FRACTAL):
        raise ModelingError("matrix_wave_invalid_geometry")
    nb = _ceil(cols, tn)
    jobs = sum(_ceil(m, tm) for m in rows) * nb * splits
    active = min(jobs, owners)
    waves = _ceil(jobs, active)
    width, extra = divmod(k_fractals, splits)
    if not extra and not cols % tn and all(not m % tm for m in rows):
        share = jobs / (active * waves)
        return MatrixWave(waves, share, share, share, share, ((waves / jobs, waves / jobs),))
    cube, operands, output = [0] * active, [0] * active, [0] * active
    copy, a_load = [0] * active, [0] * active
    row_period = active // gcd(active, nb * splits)
    col_period = active // gcd(active, splits)
    base = 0
    for m in rows:
        full_rows, tail_m = divmod(m, tm)
        full_cols, tail_n = divmod(cols, tn)
        for i in range(min(full_rows, row_period) + bool(tail_m)):
            edge_m = i == min(full_rows, row_period)
            row = full_rows if edge_m else i
            raw_m = (tail_m if edge_m else tm) * (2 if msd else 1)
            height = _align(raw_m, _FRACTAL)
            repeats = 1 if edge_m else _ceil(full_rows - i, row_period)
            for j in range(min(full_cols, col_period) + bool(tail_n)):
                edge_n = j == min(full_cols, col_period)
                col = full_cols if edge_n else j
                raw_n = tail_n if edge_n else tn
                span = _align(raw_n, _FRACTAL)
                count = repeats * (1 if edge_n else _ceil(full_cols - j, col_period))
                offset = base + (row * nb + col) * splits
                for part in range(splits):
                    owner = (offset + part) % active
                    depth = count * (width + (part < extra))
                    cube[owner] += height * span * depth
                    operands[owner] += (height * a_bits + span * b_bits) * depth
                    a_load[owner] += height * a_bits * depth
                    output[owner] += height * span * count
                    # ND MTE2 crops a ragged row. Only the later NZ load
                    # consumes the zeros completing its 16-row fractal.
                    copy[owner] += (raw_m * a_bits + raw_n * b_bits) * depth
        base += _ceil(m, tm) * nb * splits

    def balance(work: list[int]) -> float:
        return sum(work) / (active * max(work))

    total_a = sum(a_load)
    total_b = sum(operands) - total_a
    shares = tuple((a / total_a, (ab - a) / total_b) for a, ab in zip(a_load, operands, strict=True))
    return MatrixWave(waves, balance(cube), balance(operands), balance(output), balance(copy), shares)


def _critical_operand_strip(
    rows: int, cols: int, tile: _Tile, owners: int, row_bytes: float, col_bytes: float, *, align: int,
) -> float:
    """Service the busiest owner even when the last tile in a wave is partial."""
    ma, nb = _ceil(rows, tile.m), _ceil(cols, tile.n)
    period, loads = owners // gcd(owners, nb), [0.0] * owners
    for row, height, repeats in (*((r, tile.m, _ceil(ma - 1 - r, period)) for r in range(min(ma - 1, period))), (ma - 1, _align(rows - (ma - 1) * tile.m, align), 1)):
        for col in range(nb):
            loads[(row * nb + col) % owners] += repeats * (height * row_bytes + _align(min(tile.n, cols - col * tile.n), align) * col_bytes)
    return max(loads)


def _arch22_full_a_tile(spec: MatrixKernelSpec, arch: DieMicroarchSpec, tile: _Tile, a_bits: int,
                       b_bits: int, *, wide_panel: bool) -> _Tile:
    # matmul_v3_sc_splitk_al1_fullload_tiling.cpp keeps A in L1 and sizes the
    # ping-pong B panels separately from the L0 base K. A transposed ND B row
    # streams in K order, so load a whole cache sector before advancing K.
    a_l1 = _packed(tile.m * _align(spec.k, tile.quantum), a_bits)
    sector_k = _align(arch.l2_sector_bytes * 8 // b_bits, tile.quantum)
    if spec.k <= sector_k:
        return tile
    b_sector_bytes = _packed(_SLOTS * tile.n * sector_k, b_bits)
    sectors = min(_ARCH22_FULL_A_B_SECTORS if wide_panel else 1, (arch.l1_bytes - a_l1) // b_sector_bytes)
    b_k = min(sectors * sector_k, _align(spec.k, tile.quantum))
    if b_k < tile.k:
        return tile
    return replace(tile, k=b_k, l1=a_l1 + _packed(_SLOTS * tile.n * b_k, b_bits))


def _cold_strip_rates(hw: ResolvedHardwareEnv, n: int, tn: int, owners: int,
                      nominal: float, strided: float) -> tuple[float, float]:
    """One M tile fans A out to at most nb lanes. B advances in integer N waves."""
    nb = _ceil(n, tn)
    lanes = min(nb, owners)
    cold = hw.cold_aic_hbm_bw(lanes)
    first = min(nominal, cold.value) if cold.found else nominal
    full = (nb - 1) // lanes
    tail = n - full * lanes * tn
    last = cold if not nb % lanes else hw.cold_aic_hbm_bw(_ceil(tail, tn))
    tail_rate = min(strided, nominal, last.value) if last.found else min(strided, first)
    return first, n / ((n - tail) / min(strided, first) + tail / tail_rate)


def _a5_bf16_tile(spec: MatrixKernelSpec, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
                 rows: int, owners: int, *, persistent: bool, transposed_nd: bool) -> _Tile:
    """Fit an output block in L0C and size the L1 and L0 K buffers separately."""
    elem_bytes = _ACCUMULATOR_BYTES // 2
    block_cap = _DEEPGEMM_BLOCK_CAP if persistent else _A5_DENSE_BLOCK_CAP
    minimum_k = _A5_MTE1_BYTES_PER_CYCLE // elem_bytes
    hbm_rate = arch.hbm_read_gbps * 1e9
    l2_rate = hw.l2_service_bytes_per_s
    cache_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if l2_rate else 0
    cube_rate = hw.native_cube_peak_tflops("bf16") * _FLOPS_PER_TFLOP / arch.aic_count
    mte1_rate = matrix_aic_pipe_cap(hw, arch, "mte1", 1).max_rate * 1000
    mte2_rate = matrix_copy_rate(hw, arch, 1)
    setup_s = (hw.primitive_band("P03_fixpipe", "setup_ns").value_or(0)) / 1_000_000_000
    k = _align(spec.k, _FRACTAL)
    # MatMulV3 can distribute a single M strip in paired N fractals.
    slender_nd = rows <= _FRACTAL and transposed_nd and not persistent
    n_step = _A5_SLENDER_N_QUANTUM if slender_nd else _FRACTAL
    line_k = _align(_ceil(arch.l2_line_bytes, elem_bytes), _FRACTAL)
    weight_bytes = spec.n * spec.k * elem_bytes
    k_width = min(k, _SLOTS * minimum_k) * elem_bytes
    stride_rate = _strided_rate(hw, k_width, spec.k * elem_bytes, bypass=spec.l2_weight_cache_disable)
    strip_rates: dict[int, float] = {}
    best = None
    best_key = (float("inf"), 0, 0)
    for tm in range(_FRACTAL, min(block_cap, _align(rows, _FRACTAL)) + 1, _FRACTAL):
        ma = _ceil(rows, tm)
        max_n = min(block_cap, _align(spec.n, _FRACTAL),
                    arch.l0c_bytes // (_ACCUMULATOR_BYTES * tm) // _FRACTAL * _FRACTAL)
        for tn in range(max(_FRACTAL, min(n_step, max_n)), max_n + 1, n_step):
            nb = _ceil(spec.n, tn)
            c_bytes = tm * tn * _ACCUMULATOR_BYTES
            mad_m, mad_n = tm, tn
            if persistent and c_bytes > arch.l0c_bytes // _SLOTS:
                if tn % (_SLOTS * _FRACTAL) == 0:
                    mad_n //= _SLOTS
                elif tm % (_SLOTS * _FRACTAL) == 0:
                    mad_m //= _SLOTS
                else:
                    continue
            l0_k = min(arch.l0a_bytes // (mad_m * elem_bytes * _SLOTS),
                       arch.l0b_bytes // (mad_n * elem_bytes * _SLOTS))
            l0_k = l0_k // _FRACTAL * _FRACTAL
            if l0_k < _FRACTAL:
                continue
            bias_l1 = tn * _ACCUMULATOR_BYTES if spec.has_bias else 0
            panel_bytes = (tm + tn) * elem_bytes
            avail_l1 = arch.l1_bytes - bias_l1
            if avail_l1 <= 0:
                continue
            l1_k_limit = avail_l1 // (_SLOTS * panel_bytes) // _FRACTAL * _FRACTAL
            if l1_k_limit < _FRACTAL:
                continue
            if persistent:
                wide_k = _SLOTS * minimum_k
                requested_k = wide_k if (spec.k % wide_k == 0
                                         and arch.l1_bytes // (wide_k * panel_bytes) > _SLOTS) else minimum_k
            elif slender_nd:
                # GM-to-L1 fetches whole L2 lines. L0 can consume smaller
                # K slices independently when its ping-pong buffers fill.
                requested_k = max(minimum_k, line_k)
            else:
                requested_k = _SLOTS * minimum_k
            l1_k = min(requested_k, l1_k_limit, k)
            mad_k = min(l0_k, l1_k)
            waves = _ceil(ma * nb, owners)
            active = ma * nb / waves
            a_bytes = rows * spec.k * elem_bytes
            a_strip, b_strip = min(rows, tm) * spec.k * elem_bytes, min(spec.n, tn) * spec.k * elem_bytes
            a_groups, b_groups = _reload_groups(
                a_bytes, weight_bytes, a_strip, b_strip, ma, nb, cache_capacity,
                bypass=spec.l2_weight_cache_disable, persistent_owners=owners if persistent else 0,
            )
            dram = a_bytes * a_groups + weight_bytes * b_groups
            hits = a_bytes * nb + weight_bytes * ma - dram
            memory = max(dram / hbm_rate, hits / l2_rate if hits else 0) * owners / active
            if transposed_nd and not persistent and stride_rate and k_width == l1_k * elem_bytes:
                if tn not in strip_rates:
                    strip_rates[tn] = _cold_strip_rates(hw, spec.n, tn, owners, hbm_rate, stride_rate)[1]
                memory = max(memory, a_bytes * a_groups / hbm_rate + weight_bytes * b_groups / strip_rates[tn])
            compute = waves * 2 * tm * tn * k / cube_rate
            load = waves * panel_bytes * k / mte1_rate
            memory = max(memory, waves * panel_bytes * k / mte2_rate)
            output_parts = (tm // mad_m) * (tn // mad_n)
            # Fill and drain one K panel, then retire at the slowest service rate.
            steady = max(memory, compute, load)
            cost = steady + (memory + compute + load - steady) * l1_k / k
            cost += waves * output_parts * setup_s
            key = (cost, tm, tn)
            if key < best_key:
                best_key = key
                best = _Tile(tm, tn, l1_k, _SLOTS * mad_m * mad_k * elem_bytes,
                             _SLOTS * mad_n * mad_k * elem_bytes, _SLOTS * panel_bytes * l1_k + bias_l1,
                             c_bytes, _FRACTAL, output_parts)
    if best is None:
        raise ValueError("matrix_onchip_capacity_cannot_hold_one_k_fractal")
    return best


def _reload_groups(a_bytes: int, b_bytes: int, a_tile: int, b_tile: int,
                   ma: int, nb: int, capacity: int, *, bypass: bool,
                   persistent_owners: int = 0) -> tuple[int, int]:
    """Count complete operand traversals for the cheapest feasible L2 swizzle."""
    if bypass:
        return (1 if a_tile <= capacity else nb), ma
    if a_tile + b_tile > capacity:
        return nb, ma
    if not a_tile or not b_tile:
        # One operand is already on chip. Keep each opposing strip stationary.
        return 1, 1
    if persistent_owners:
        m_span = min(ma, _SWIZZLE_M)
        n_span = min(nb, max(1, persistent_owners // m_span))
        a_live = min(a_bytes, m_span * a_tile)
        b_live = min(b_bytes, n_span * b_tile)
        return (1 if a_live + b_live <= capacity else _ceil(nb, n_span),
                1 if a_live + b_bytes <= capacity else _ceil(ma, m_span))
    # Each traversal holds one strip stationary, leaving one opposing tile
    # live. When the entire opposing operand fits, it survives across strips.
    m_groups = 1 if b_bytes + a_tile <= capacity else _ceil(ma, (capacity - b_tile) // a_tile)
    n_groups = 1 if a_bytes + b_tile <= capacity else _ceil(nb, (capacity - a_tile) // b_tile)
    return (1, m_groups) if (m_groups - 1) * b_bytes <= (n_groups - 1) * a_bytes else (n_groups, 1)


def _bracket_rate(points: list[tuple[int, float]], target: int) -> float:
    if target <= points[0][0]:
        return points[0][1]
    for (lo, low_rate), (hi, high_rate) in pairwise(points):
        if target <= hi:
            return low_rate + (high_rate - low_rate) * (target - lo) / (hi - lo)
    return points[-1][1]


def _strided_rate(hw: ResolvedHardwareEnv, row: int, stride: int, *, bypass: bool) -> float | None:
    if row >= stride:
        return None
    curves: dict[int, list[tuple[int, float]]] = {}
    for point in hw.primitive_binding.strided_cold_surface:
        if point.l2_cached != bypass:
            curves.setdefault(point.row_bytes, []).append((point.stride_bytes, point.bps_p50))
    if not curves:
        return None
    # Clamp independently for each measured row, then interpolate between rows.
    # Strides beyond the last sample still use the strided copy path.
    return _bracket_rate([(width, _bracket_rate(sorted(curve), stride))
                          for width, curve in sorted(curves.items())], row)


def matrix_strided_service(hw: ResolvedHardwareEnv, size: int, row: int, stride: int, *,
                           bypass: bool, contiguous_rate: float) -> float:
    """Elapsed P01 service for an ND panel, in seconds, including the active-core ceiling."""
    rate = _strided_rate(hw, row, stride, bypass=bypass)
    return size / min(contiguous_rate, rate) if rate is not None else size / contiguous_rate


def matrix_copy_rate(hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active: int) -> float:
    """Apply the calibrated per-lane limit before accounting for a ragged wave."""
    nominal = arch.chip_pipe_rate("mte2_aic")
    calibrated = hw.pipe_rate_contract("mte2_aic").value.replay_rate
    return min(nominal, calibrated) * active / arch.aic_count


def _port(port: TensorPortContract | None, default: str) -> Slot[PortName]:
    return Slot.of(PortName(port.port_name if port is not None else default))


def _named_port(ports: tuple[TensorPortContract, ...], *names: str) -> TensorPortContract | None:
    return next((port for port in ports if port.port_name in names), None)


def _read(die: int, useful: int, aligned: int, misses: int, granule: int, *, bypass: bool = False,
          vector: bool = False, operand_port: Slot[PortName] = EMPTY_SLOT) -> DirectionalHbmAccess:
    return DirectionalHbmAccess(die, "read", useful, aligned, aligned - misses, misses, granule,
                                misses, "mte2_aiv" if vector else "mte2_aic", bypass,
                                operand_port=operand_port)


def _panel_access(access: DirectionalHbmAccess, panels: int, full_k: int, issued_k: int,
                  *, tail: bool) -> DirectionalHbmAccess:
    repeat = panels - 1
    sector = access.sector_bytes
    hit = access.hit_bytes * full_k // (issued_k * sector) * sector
    miss = access.miss_bytes * full_k // (issued_k * sector) * sector
    # A miss spans L2 sectors, while service spans DRAM bursts. On 9382
    # a 4-byte scale is one 512-byte miss but only one 128-byte burst.
    # Attribute the service to the panels carrying those misses. Rounding
    # their signed difference to a sector can create a negative transfer.
    service = access.dram_service_bytes * miss // access.miss_bytes if access.miss_bytes else 0
    aligned = hit + miss
    padding = access.aligned_bytes - access.logical_bytes
    tail_aligned = access.aligned_bytes - repeat * aligned
    panel_padding = max(min(aligned, padding * full_k // issued_k), _ceil(max(0, padding - tail_aligned), repeat))
    logical = aligned - panel_padding
    if tail:
        hit = access.hit_bytes - repeat * hit
        miss = access.miss_bytes - repeat * miss
        service = access.dram_service_bytes - repeat * service
        logical = access.logical_bytes - repeat * logical
    return replace(access, logical_bytes=logical, aligned_bytes=hit + miss,
                   hit_bytes=hit, miss_bytes=miss, dram_service_bytes=service)


def matrix_panel_waves(stages: tuple[LeafStageSpec, ...], owner: int, panels: int, full_k: int,
                       issued_k: int, *, load_setup_ms: float = 0.0,
                       load_k: int = 0, k_loop_tail: int = 0, output_waves: int = 1) -> tuple[TileWaveSpec, ...]:
    cube_index = next(i for i, stage in enumerate(stages) if stage.stage_role is StageRole.CUBE_COMPUTE)
    k_end = cube_index + 1 + k_loop_tail
    k_stages, epilogue = stages[:k_end], stages[k_end:]
    k_edges = tuple(
        SyncEdge(a.stage_id, b.stage_id, "barrier_aic" if b.stage_role is StageRole.SYNC else "data")
        for a, b in pairwise(k_stages)
    )
    done = (*k_stages[-1:], *epilogue)
    epilogue_edges = tuple(
        SyncEdge(a.stage_id, b.stage_id, "barrier_aic" if b.stage_role is StageRole.SYNC else "data")
        for a, b in pairwise(done)
    )
    if panels == 1:
        if load_setup_ms:
            stages = tuple(replace(stage, latency_ms=load_setup_ms * _ceil(issued_k, load_k))
                           if stage.stage_role is StageRole.LOAD_L0 else stage for stage in stages)
        phase = WavePhaseSpec("k_tail", stages, k_edges + epilogue_edges)
        return (TileWaveSpec(0, (owner,), (phase,)),)

    # A regular double-buffered L0C grid can feed the next MN wave as soon
    # as the prior operands leave L1. Do not charge pipeline fill on an
    # aggregate containing every output wave. Tail panels keep their exact K.
    continuous = output_waves > 1 and issued_k == panels * full_k and not k_loop_tail
    if continuous:
        panels *= output_waves
        issued_k *= output_waves
        load_setup_ms /= output_waves
    # Each named pipe serializes across iterations. Lag edges guard the
    # two physical slots of each independent L1 and L0 ping-pong pair.
    read, load, cube = k_stages[0], k_stages[cube_index - 1], k_stages[cube_index]
    k_edges += (
        SyncEdge(load.stage_id, read.stage_id, "loop_lag", 2),
        SyncEdge(cube.stage_id, load.stage_id, "loop_lag", 2),
    )
    if k_loop_tail > 0:
        publish = k_stages[cube_index + 1]
        k_edges += (SyncEdge(publish.stage_id, cube.stage_id, "loop_lag", 2),)
        if k_stages[-1] is not publish:
            k_edges += (SyncEdge(k_stages[-1].stage_id, publish.stage_id, "loop_lag", 2),)

    def panel(tail: bool) -> tuple[LeafStageSpec, ...]:
        extent = issued_k - full_k * (panels - 1) if tail else full_k

        def share(amount: float) -> float:
            full = amount * full_k // issued_k
            return amount - full * (panels - 1) if tail else full

        return tuple(replace(
            stage,
            work=ResourceWorkTerms(
                aic_flops=tuple((dtype, share(amount)) for dtype, amount in stage.work.aic_flops),
                aiv_ops=share(stage.work.aiv_ops),
                aiv_ops_by_dtype=tuple((dtype, share(amount)) for dtype, amount in stage.work.aiv_ops_by_dtype),
                mte1_bytes=share(stage.work.mte1_bytes),
                mte2_aic_bytes=share(stage.work.mte2_aic_bytes),
                mte2_aiv_bytes=share(stage.work.mte2_aiv_bytes),
                mte3_bytes=share(stage.work.mte3_bytes),
                fixpipe_bytes=share(stage.work.fixpipe_bytes),
                extended=tuple(replace(term, amount=share(term.amount)) for term in stage.work.extended),
                hbm_read_bytes=share(stage.work.hbm_read_bytes),
                hbm_write_bytes=share(stage.work.hbm_write_bytes),
            ),
            latency_ms=(
                load_setup_ms * _ceil(extent, load_k) if load_setup_ms and stage is load
                else stage.latency_ms * extent / issued_k
            ),
            hbm_accesses=tuple(_panel_access(access, panels, full_k, issued_k, tail=tail)
                               for access in stage.hbm_accesses),
        ) for stage in k_stages)

    slots_depth = _SLOTS if len(k_stages) <= 3 else min(2 * _SLOTS, len(k_stages) - 1)
    if continuous:
        slots_depth = max(slots_depth, 2 * _SLOTS - 1)
    phases = (WavePhaseSpec("k_ping_pong", panel(False), k_edges, repeat_count=panels - 1),
              WavePhaseSpec("k_tail", (*panel(True), *epilogue), k_edges + epilogue_edges))
    return (TileWaveSpec(0, (owner,), phases, slots_depth=slots_depth),)


def matrix_sum_work(stages: tuple[LeafStageSpec, ...], precision: ComputePrecision) -> ResourceWorkTerms:
    vector = tuple(term for stage in stages for term in stage.work.aiv_ops_by_dtype)
    cube = sum(stage.work.total_aic_flops for stage in stages)
    accesses = tuple(access for stage in stages for access in stage.hbm_accesses)
    return ResourceWorkTerms(
        aic_flops=((precision, cube),) if cube else (), aiv_ops=sum(ops for _, ops in vector),
        extended=tuple(term for stage in stages for term in stage.work.extended),
        aiv_ops_by_dtype=vector, mte1_bytes=sum(stage.work.mte1_bytes for stage in stages),
        mte2_aic_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aic"),
        mte2_aiv_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte2_aiv"),
        mte3_bytes=sum(access.aligned_bytes for access in accesses if access.copy_pipe == "mte3")
        + sum(stage.work.mte3_bytes for stage in stages if not stage.hbm_accesses),
        fixpipe_bytes=sum(stage.work.fixpipe_bytes for stage in stages)
        + sum(access.aligned_bytes for access in accesses if access.copy_pipe == "fixpipe"),
        hbm_read_bytes=sum(access.dram_service_bytes for access in accesses if access.direction == "read")
        + sum(stage.work.hbm_read_bytes for stage in stages if not stage.hbm_accesses),
        hbm_write_bytes=sum(access.dram_service_bytes for access in accesses if access.direction == "write")
        + sum(stage.work.hbm_write_bytes for stage in stages if not stage.hbm_accesses),
        l2_bytes=sum(access.hit_bytes for access in accesses) + sum(stage.work.l2_bytes for stage in stages),
    )


def _gm_bytes(port: TensorPortContract | None, size: int) -> int:
    return 0 if port is not None and port.onchip_ub_resident else size


@dataclass(frozen=True, slots=True)
class _OperandTraffic:
    stage: LeafStageSpec
    a: DirectionalHbmAccess
    b: DirectionalHbmAccess
    working_set: int
    l2_capacity: int
    compulsory: int
    elapsed_copy: bool


def _bound(read_bytes: int, spec: MatrixKernelSpec, precision: ComputePrecision,
           hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, *, stores: bool) -> TheoreticalLowerBound:
    if not (spec.m and spec.n and spec.k):
        return TheoreticalLowerBound(0, 0, 0, l_star_us=0)
    cube = 2 * spec.batch_groups * spec.m * spec.n * spec.k / (hw.native_cube_peak_tflops(precision) * 1e6)
    output = _packed(spec.batch_groups * spec.m * spec.n, _bits(spec.output_dtype))
    compute = max(cube, output * 1e6 / arch.chip_pipe_rate("fixpipe"))
    warm = 0
    l2_floor = 0.0
    l2_rate = hw.l2_service_bytes_per_s
    if arch.l2_bytes > 0 and l2_rate > 0:
        # Any legal implementation can start with up to the physical L2
        # capacity already resident, regardless of this replay's cache policy.
        warm = min(read_bytes, arch.l2_bytes)
        has_l2 = any(pipe == "l2" for pipe, _ in arch.pipe_rates_per_s)
        l2_upper = hw.chip_physical_upper_rate("l2") if has_l2 else l2_rate
        l2_to_aic = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aic_l2"), 0.0)
        l2_floor = warm * 1e6 / max(l2_upper, l2_to_aic, arch.chip_pipe_rate("mte2_aic"))
    read = (read_bytes - warm) / (arch.hbm_read_gbps * 1000)
    write = output / (arch.hbm_write_gbps * 1000) if stores else 0
    hbm = hbm_service_time(read, write, arch.hbm_rw_alpha)
    memory = max(hbm, l2_floor)
    return TheoreticalLowerBound(compute, memory, 0, l_star_us=max(compute, memory))


def matrix_load_cap(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active_aic: int, *,
    a_bytes: int, b_bytes: int, transpose_b: bool, scale_bytes: int = 0,
    transpose_a: bool = False, fp4: bool = False, native_mx: bool = False,
    l0_fractions: tuple[tuple[float, float], ...] = (), scale_a_bytes: int = 0,
) -> PipeCapTerm:
    """Native LoadData2DMx accounts for both streams. Parallel scales use a separate port."""
    modes = dict(arch.service_mode_rates_per_s)
    if hw.rate_overlay.present:
        modes.update(hw.rate_overlay.value.rates)
    b_mode = "mte1_l0b_transpose" if transpose_b and "mte1_l0b_transpose" in modes else "mte1_l0b"
    # Disabled tables use the declared die's physical MTE1 ports.
    base = arch.chip_pipe_rate("mte1")
    if ("mte1_l0a" in modes) != ("mte1_l0b" in modes):
        raise ModelingError("matrix_load_service_partial_declaration")
    if "mte1_l0a" in modes:
        a_rate, b_rate = modes["mte1_l0a"], modes[b_mode]
    else:
        a_rate = b_rate = base
    if fp4 and arch.has_l0c_to_ub:
        outer = arch.aic_count * arch.clock_hz * _FP4_K_OUTER_BYTES_PER_CYCLE
        if transpose_a:
            a_rate = min(a_rate, outer)
        if not transpose_b:
            b_rate = min(b_rate, outer)
    if min(a_rate, b_rate, active_aic, a_bytes + b_bytes) <= 0:
        raise ModelingError("matrix_load_service_required")
    if not 0 <= scale_a_bytes <= scale_bytes:
        raise ModelingError("matrix_load_scale_plane_mismatch")
    scale_width = _MX_SCALE_BYTES_PER_CYCLE if native_mx else _PARALLEL_SCALE_BYTES_PER_CYCLE
    shared = hw.pipe_rate_contract("mte1").value.replay_rate
    # Each owner sees both directional LoadData limits and its share of
    # the common MTE1 port. An idle neighbor cannot donate that port.
    def owner_time(a: float, b: float) -> float:
        a_load, b_load = a_bytes * a, b_bytes * b
        payload_s = arch.aic_count * max(a_load / a_rate + b_load / b_rate, (a_load + b_load) / shared)
        scale_s = (scale_a_bytes * a + (scale_bytes - scale_a_bytes) * b) / (arch.clock_hz * scale_width)
        return payload_s + scale_s if native_mx else max(payload_s, scale_s)

    shares = l0_fractions or ((1 / active_aic, 1 / active_aic),)
    charged = a_bytes + b_bytes + (scale_bytes if native_mx else 0)
    rate = charged / max(owner_time(a, b) for a, b in shares)
    return PipeCapTerm("mte1", rate / 1000)


def matrix_paired_aivs(
    stream: StreamOverlapContract, arch: DieMicroarchSpec, aic: tuple[int, ...], *, both: bool,
) -> tuple[int, ...]:
    """Map sub-blocks to the physical AIVs paired with each participating Cube."""
    lanes = range(_SLOTS if both else 1)
    pairs = tuple(_SLOTS * owner + lane for owner in aic for lane in lanes)
    allowed = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    if not set(pairs).issubset(allowed):
        raise ModelingError("matrix_mix_paired_aiv_unavailable")
    return pairs


def matrix_handoff_ms(hw: ResolvedHardwareEnv, *, local: bool) -> float:
    metric = "mode4_intra_block_ns" if local else "mode2_paired_ns"
    band = hw.primitive_band("P13_crosscore_sync", metric)
    if not band.found:
        if hw.primitive_binding.mode == "disabled":
            return 0.0
        raise ModelingError(f"sync_latency_unpriced:P13_crosscore_sync:{metric}")
    return band.value / 1e6


def matrix_split_k(spec: MatrixKernelSpec, hw: ResolvedHardwareEnv, owners: int, slots: int, panel: int,
                   *, whole_wave: bool = False) -> int:
    """MatMulV3 SupportMultiSplitK and Arch35 Stream-K use spare MN owners."""
    if spec.split_k > 1 or slots >= owners or spec.batch_groups != 1:
        return spec.split_k
    if hw.soc_arch == "A5":
        if spec.k < _ARCH35_SPLIT_K_MIN:
            return 1
        target = _ceil(owners, slots) if spec.m <= _FRACTAL and not whole_wave else owners // slots
        return max(1, min(target, _ceil(spec.k, panel)))
    eligible = (
        (spec.k >= min(owners * _ARCH22_SINGLE_K, _ARCH35_SPLIT_K_MIN) and slots * _SLOTS <= owners)
        or (spec.compute_dtype == "fp32" and not spec.is_hf32 and max(spec.m, spec.n) <= _ARCH22_SMALL_MN
            and spec.k >= _ARCH22_FP32_SPLIT_K_MIN)
        or (spec.transpose_a and not spec.transpose_b and max(spec.m, spec.n) <= _ARCH22_TN_MN
            and _ARCH22_TN_K_MIN <= spec.k <= _ARCH22_TN_K_MAX)
        or spec.k >= _ARCH22_SPLIT_K_LARGE
    )
    return max(1, min(owners // slots, _ceil(spec.k, panel))) if eligible else 1


def matrix_aic_pipe_cap(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, pipe: Literal["mte1", "fixpipe"],
    active_aic: int,
) -> PipeCapTerm:
    """Resolve measured per-AIC ceilings before the shared Engine lowerer reads the cap."""
    primitive: PrimitiveId
    metrics: tuple[str, ...]
    if pipe == "mte1":
        primitive = "P02_load_data"
        metrics = ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic")
    else:
        primitive = "P03_fixpipe"
        metrics = ("fixpipe_out_bytes_per_s_per_aic",)
    rate = arch.chip_pipe_rate(pipe, active_units=Slot.of(active_aic))
    for metric in metrics:
        per_aic = hw.primitive_band(primitive, metric)
        if not per_aic.found:
            per_aic = hw.primitive_band(primitive, metric, stat="certified_upper_capacity")
        if per_aic.found:
            cap = PipeCapTerm(pipe, per_aic.value, rate_scope="per_aic")
            rate = min(rate, cap.resolved_chip_rate(arch, active_units=active_aic))
    return PipeCapTerm(pipe, rate / 1000, rate_scope="chip_total")


def matrix_cold_read_startup_ns(hw: ResolvedHardwareEnv) -> float:
    # The cold-copy ramp measures elapsed time. Its initial affine segment
    # separates the fixed request startup from the bytes delivered on that path.
    samples, _ = hw.routing_dma_ramps
    if len(samples) < _SLOTS:
        return 0.0
    (first_bytes, first_ms), (next_bytes, next_ms) = samples[:_SLOTS]
    return max(0.0, first_ms - first_bytes * (next_ms - first_ms) / (next_bytes - first_bytes)) * 1e6


def _double_buffer(
    hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, active: int, steps: int, waves: int, read_rate: float,
) -> ActiveCoreDoubleBufferSpec:
    nominal = arch.chip_pipe_rate("mte2_aic", active_units=Slot.of(active))
    # The cold GM and warm MTE2 curves both report aggregate B/s for
    # the active AICs. Do not apply another installed-core fraction.
    warm = hw.warm_aic_mte2_bw(active)
    if warm.found:
        mte = min(nominal, warm.value)
    else:
        measured = hw.primitive_band("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core")
        mte = min(nominal, measured.value * active) if measured.found else nominal
    cold = hw.cold_aic_hbm_bw(active)
    if cold.found:
        read_rate = min(read_rate, cold.value)
    return ActiveCoreDoubleBufferSpec(
        active_cores=active, total_cores=arch.aic_count, buffer_slots=_SLOTS, k_steps_per_tile=steps,
        tile_waves=waves, dram_read_cap_bytes_per_s=min(read_rate, mte),
        mte_read_cap_bytes_per_s=mte, first_miss_rtt_ns=matrix_cold_read_startup_ns(hw),
    )


@dataclass(frozen=True, slots=True)
class _DenseLaunch:
    """Dense matrix call after ABI, batch and stream resolution."""

    op: PhysicalKernelOp
    hw: ResolvedHardwareEnv
    arch: DieMicroarchSpec
    spec: MatrixKernelSpec
    stream: StreamOverlapContract
    rows: int
    precision: ComputePrecision


@dataclass(frozen=True, slots=True)
class _DenseOperands:
    """Physical data, offset and scale operands and their decode requirements."""

    a_bits: int
    a_port: TensorPortContract | None
    b_bits: int
    b_port: TensorPortContract | None
    banks: int
    data: tuple[TensorPortContract, ...]
    die: int
    mixed_b: bool
    mx: MxQuantEpilogueParams | None
    mx_a: bool
    mx_b: bool
    offset_port: TensorPortContract | None
    out_bits: int
    scale_a: int
    scale_a_port: TensorPortContract | None
    scale_b: int
    scale_b_port: TensorPortContract | None
    weight_only: bool


def _dense_operands(launch: _DenseLaunch) -> _DenseOperands:
    op, spec = launch.op, launch.spec
    launch.hw.native_cube_peak_tflops(launch.precision)
    die = op.occurrence_key[2]
    a_bits, b_bits, out_bits = _bits(spec.dtype_a), _bits(spec.dtype_b), _bits(spec.output_dtype)
    banks = spec.batch_groups
    mx = spec.mx_quant.value if spec.mx_quant.present else None
    scale_a_port = _named_port(op.input_ports, "scale_a", "activation_scales", "activation_scale",
                               "x_scale", "x1_scale", "pertoken_scale", "per_token_scale")
    scale_b_port = _named_port(op.input_ports, "scale_b", "weight_scales", "weight_scale", "x2_scale", "scale",
                               "antiquant_scale")
    offset_port = _named_port(op.input_ports, "antiquant_offset", "weight_offset", "offset")
    # A partial port list can bind just the persistent B allocation.
    # Named operands take priority, then the ABI's positional A, B order.
    data = tuple(p for p in op.input_ports
                 if p not in (scale_a_port, scale_b_port, offset_port) and p.port_name != OperandName.BIAS.value)
    b_port = _named_port(data, "weight", "weights", "w", "x2", "b")
    a_port = _named_port(data, "x", "x1", "a", "activation", "input")
    if a_port is None:
        a_port = next((p for p in data if p is not b_port), None)
    if b_port is None:
        b_port = next((p for p in data if p is not a_port), None)
    mx_a = bool(mx and mx.act_mx_scaled) or _mx_encoded(spec.dtype_a, spec.activation_scale_format)
    mx_b = bool(mx and mx.weight_mx_scaled) or _mx_encoded(spec.dtype_b, spec.weight_scale_format)
    scale_a = scale_a_port.physical_bytes if scale_a_port else _scale_bytes(banks * spec.m, spec.k, spec.dtype_a, a_port, mx=mx_a)
    scale_b = (scale_b_port.physical_bytes if scale_b_port else (op.implicit_weight_scale_bytes if mx_b else 0)
               or _scale_bytes(banks * spec.n, spec.k, spec.dtype_b, b_port, mx=mx_b))
    weight_only = (op.abi_binding.aclnn_symbol == cann_symbols.WeightQuantBatchMatmulV2
                   or (a_bits == _FRACTAL and spec.dtype_b in {DTypeCode.INT8, DTypeCode.INT4}))
    # WeightQuantBatchMatmulV2TilingFixpipe::Check{Dtype,Shape}IsCapable.
    fix_antiquant = (
        weight_only and b_bits == 8 and spec.output_dtype == DTypeCode.FP16
        and (spec.weight_scale_format == DTypeCode.INT64 or (scale_b_port is not None and scale_b_port.dtype == DTypeCode.INT64))
        and spec.n % _WEIGHT_FIX_ALIGN == spec.k % _WEIGHT_FIX_ALIGN == 0 and spec.m <= _WEIGHT_FIX_MAX_M
        and not spec.transpose_a and spec.transpose_b and not (mx and mx.weight_scale_group_size)
    )
    mixed_b = not fix_antiquant and (
        weight_only or (mx_a and mx_b and a_bits == 8 and b_bits == 4) or bool(mx and mx.dequant_before_compute)
    )
    if not scale_a and spec.activation_scale_format:
        groups = _ceil(spec.k, mx.activation_scale_group_size) if mx and mx.activation_scale_group_size else 1
        scale_a = _packed(banks * spec.m * groups, _bits(spec.activation_scale_format))
    if not scale_b and spec.weight_scale_format:
        groups = _ceil(spec.k, mx.weight_scale_group_size) if mx and mx.weight_scale_group_size else 1
        scale_b = _packed(banks * spec.n * groups, _bits(spec.weight_scale_format))
    return _DenseOperands(
        a_bits=a_bits, a_port=a_port, b_bits=b_bits, b_port=b_port, banks=banks, data=data, die=die,
        mixed_b=mixed_b, mx=mx, mx_a=mx_a, mx_b=mx_b, offset_port=offset_port, out_bits=out_bits,
        scale_a=scale_a, scale_a_port=scale_a_port, scale_b=scale_b, scale_b_port=scale_b_port,
        weight_only=weight_only,
    )


@dataclass(frozen=True, slots=True)
class _DenseGrid:
    """Partitioned Cube owners, K slices and pipelining strategy."""

    arch22: bool
    auto_tile: bool
    buffered: bool
    impl: str
    issued_k: int
    k_fractals: int
    ma: int
    nb: int
    owner_tiles: int
    panel_count: int
    panel_k: int
    persistent: bool
    quantum: int
    short_strip: bool
    splits: int
    strip_share: float
    tile: _Tile
    units: tuple[int, ...]


def _dense_grid(launch: _DenseLaunch, operands: _DenseOperands) -> _DenseGrid:
    op, hw, arch = launch.op, launch.hw, launch.arch
    spec, rows, precision = launch.spec, launch.rows, launch.precision
    a_bits, b_bits, b_port = operands.a_bits, operands.b_bits, operands.b_port
    banks, mixed_b, mx_a = operands.banks, operands.mixed_b, operands.mx_a
    mx_b = operands.mx_b
    available = launch.stream.aic_core_partition or tuple(range(arch.aic_count))
    impl = op.abi_binding.implementation_id
    persistent = impl.startswith("deepgemm_ascend.bf16_gemm_")
    explicit_tile = spec.tile_m or spec.tile_n or spec.tile_k
    slender_shape = banks == 1 and rows <= _FRACTAL and impl in _DENSE_MATMUL_IMPLEMENTATIONS
    strip_eligible = (
        banks == 1 and (impl == cann_symbols.Matmul or slender_shape)
        and precision in {DTypeCode.BF16, DTypeCode.FP16} and a_bits == b_bits == _FRACTAL
        and not (mx_a or mx_b or mixed_b or spec.has_bias or spec.split_k > 1)
    )
    # More independent N panels let the owner issue path hide in the
    # regular tile schedule. Blend out the strip-specific issue cost
    # over the next bank of panels.
    strip_share = min(1.0, max(0.0, (_OUTPUT_STRIP_MAX_N - spec.n) / _OUTPUT_STRIP_FULL_N))
    short_strip = strip_eligible and strip_share > 0
    slender = slender_shape and not short_strip
    auto_tile = (banks == 1 and hw.soc_arch == DeviceArch.A5.value and precision == DTypeCode.BF16.value and a_bits == b_bits == _FRACTAL
                 and not (mx_a or mx_b or mixed_b or spec.is_hf32)
                 and spec.split_k == 1 and not explicit_tile
                 and (persistent or impl in _DENSE_MATMUL_IMPLEMENTATIONS))
    arch22 = (banks == 1 and hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value} and impl in _DENSE_MATMUL_IMPLEMENTATIONS
              and precision in {DTypeCode.BF16, DTypeCode.FP16} and a_bits == b_bits == _FRACTAL
              and not (mx_a or mx_b or mixed_b or spec.tile_k or spec.split_k > 1))
    transposed_nd = spec.transpose_b and (b_port.storage_format if b_port else spec.layout_b) == PhysicalLayout.ND.value
    full_a = arch22 and transposed_nd and not spec.transpose_a
    # Keep the L0C footprint fixed while Arch35's wider M strip reuses
    # the same narrow weight panel. The panel geometry is independent
    # of the number of M waves.
    tiling_spec = spec
    if short_strip and hw.soc_arch == DeviceArch.A5.value and not explicit_tile:
        tile_n = ceil(_FRACTAL + (_DEFAULT_TILE_MN // _SLOTS - _FRACTAL) * strip_share)
        tiling_spec = replace(spec, tile_m=_DEFAULT_TILE_MN * _SLOTS, tile_n=tile_n)
    tile = (_a5_bf16_tile(spec, hw, arch, rows, len(available), persistent=persistent,
                          transposed_nd=transposed_nd) if auto_tile and not short_strip else
            _tile(tiling_spec, arch, rows, a_bits, a_bits if mixed_b else b_bits, mx_a, mx_b, mixed_b,
                  sector_aligned_owners=len(available) if arch22 and not short_strip else 0,
                  full_a=full_a and slender))
    if short_strip and hw.soc_arch == DeviceArch.A5.value and not explicit_tile:
        # L0 issues shorter copies as M grows. L1 still fetches whole
        # sectors so the shorter L0 slice never reloads part of a row.
        l1_row_bytes = _SLOTS * (_packed(tile.m, a_bits) + _packed(tile.n, b_bits))
        sector_k = _align(arch.l2_sector_bytes * 8 // a_bits, tile.quantum)
        requested_k = _align(_DEFAULT_TILE_MN, sector_k)
        l1_k = min(_align(spec.k, tile.quantum), requested_k, arch.l1_bytes // l1_row_bytes)
        l1_k = max(tile.k, l1_k // tile.quantum * tile.quantum)
        tile = replace(tile, k=l1_k, l1=l1_k * l1_row_bytes)
    if full_a and (short_strip or rows <= tile.m):
        tile = _arch22_full_a_tile(spec, arch, tile, a_bits, b_bits, wide_panel=slender)
    # Split boundaries are whole Cube K fractals, with a single physical tail.
    quantum = tile.quantum
    k_fractals = _ceil(spec.k, quantum)
    slots = banks * _ceil(rows, tile.m) * _ceil(spec.n, tile.n)
    split_limit = (matrix_split_k(spec, hw, len(available), slots, tile.k)
                   if impl in _DENSE_MATMUL_IMPLEMENTATIONS and not (mixed_b or explicit_tile) else spec.split_k)
    splits = min(split_limit, k_fractals)
    if splits > 1:
        short_strip = slender = auto_tile = False
    slice_fractals, _ = divmod(k_fractals, splits)
    panel_k = min(tile.k, slice_fractals * quantum) if splits > 1 else tile.k
    if panel_k < tile.k:
        tile = replace(tile, k=panel_k, a=tile.a * panel_k // tile.k,
                       b=tile.b * panel_k // tile.k, l1=tile.l1 * panel_k // tile.k)
    ma, nb = _ceil(rows, tile.m), _ceil(spec.n, tile.n)
    owner_tiles = banks * ma * nb * splits
    units = available[:owner_tiles]
    # An inline scale shares payload residency. Explicit planes can have independent producers.
    if operands.offset_port is not None and b_port is not None and b_port.scales.packing == ScalePacking.SCALE_OFFSET.value:
        raise ModelingError("matrix_offset_declared_twice")
    issued_k = k_fractals * quantum
    panel_count = _ceil(issued_k, panel_k * splits)
    # An ND strip keeps the same K pipeline beyond a single 16-row MMAD.
    buffered = slender or (
        transposed_nd and panel_count > 1 and banks == 1 and splits == 1
        and not (short_strip or mixed_b or mx_a or mx_b) and impl in _DENSE_MATMUL_IMPLEMENTATIONS
        and precision in {DTypeCode.BF16, DTypeCode.FP16}
    )
    return _DenseGrid(
        arch22=arch22, auto_tile=auto_tile, buffered=buffered, impl=impl, issued_k=issued_k,
        k_fractals=k_fractals, ma=ma, nb=nb, owner_tiles=owner_tiles, panel_count=panel_count,
        panel_k=panel_k, persistent=persistent, quantum=quantum, short_strip=short_strip, splits=splits,
        strip_share=strip_share, tile=tile, units=units,
    )


def _dense_reads(
    launch: _DenseLaunch, operands: _DenseOperands, grid: _DenseGrid,
) -> _OperandTraffic:
    op, spec = launch.op, launch.spec
    a_port, b_port = operands.a_port, operands.b_port
    return DenseMatrixLeaf._operands(
        op, launch.hw, launch.arch, spec, launch.rows, grid.tile, grid.ma, grid.nb, grid.units, a_port, b_port,
        operands.a_bits, operands.b_bits,
        _gm_bytes(operands.scale_a_port or a_port, operands.scale_a),
        _gm_bytes(operands.scale_b_port or b_port, operands.scale_b),
        operands.mixed_b, auto_tile=grid.auto_tile, buffered=grid.buffered,
        scale_a_name=_port(operands.scale_a_port, "scale_a"), scale_b_name=_port(operands.scale_b_port, "scale_b"),
        offset_port=operands.offset_port,
    )


@dataclass(frozen=True, slots=True)
class _WeightStages:
    """Panel reloads and vector dequantization on paired AIV lanes."""

    burst: int
    compulsory: int
    granule: int
    l2_capacity: int
    read: LeafStageSpec
    ub: int
    vector_stages: tuple[LeafStageSpec, ...]
    weight_ring: int
    working_set: int


def _dense_weight_stages(
    launch: _DenseLaunch, operands: _DenseOperands, grid: _DenseGrid, traffic: _OperandTraffic,
) -> _WeightStages:
    arch, spec = launch.arch, launch.spec
    a_bits, die = operands.a_bits, operands.die
    panel_k, tile, units = grid.panel_k, grid.tile, grid.units
    read, working_set, l2_capacity = traffic.stage, traffic.working_set, traffic.l2_capacity
    compulsory = traffic.compulsory
    burst, granule = arch.hbm_burst_granule_bytes, arch.l2_sector_bytes
    vector_stages: tuple[LeafStageSpec, ...] = ()
    ub = weight_ring = 0
    if operands.mixed_b:
        paired_aiv = matrix_paired_aivs(launch.stream, arch, units, both=True)
        ub = _packed(tile.n * panel_k, operands.b_bits) + _packed(tile.n * panel_k, a_bits)
        if ub > arch.ub_bytes:
            raise ValueError(f"matrix_dequant_ub_capacity:{ub}>{arch.ub_bytes}")
        decoded = operands.banks * spec.n * spec.k * grid.ma
        unpacked_bytes = _packed(decoded, a_bits)
        read = replace(read, placement=(*read.placement, PipePlacement("mte2_aiv", paired_aiv)))
        vector_stages = (LeafStageSpec(
            "decode_weight", ResourceWorkTerms(
                aiv_ops_by_dtype=(("fp32", decoded * (_WEIGHT_ANTIQ_OPS if operands.weight_only else 2)),),
            ), allocations=(BufferAllocation("weight_decode", "ub", ub, paired_aiv),),
            placement=(PipePlacement("aiv", paired_aiv),),
        ),)
        handoffs = _ceil(grid.owner_tiles, len(units)) * _ceil(spec.k, panel_k)
        handoff_ms = handoffs * matrix_handoff_ms(launch.hw, local=arch.has_ub_to_l1)
        if arch.has_ub_to_l1:
            vector_stages += (LeafStageSpec(
                "weight_to_l1", ResourceWorkTerms(extended=(PipeWorkTerm("mte3_ub_l1", unpacked_bytes, "bytes"),)),
                latency_ms=handoff_ms, placement=(PipePlacement("mte3_ub_l1", paired_aiv),),
            ),)
        else:
            # Four panel buffers are recycled. Count the GM publish and reload once each.
            weight_ring = _WEIGHT_RING_SLOTS * len(units) * _packed(tile.n * panel_k, a_bits)
            staged = _align(unpacked_bytes, burst)
            write = DirectionalHbmAccess(die, "write", unpacked_bytes, staged, 0, staged, burst, staged, "mte3")
            vector_stages += (
                LeafStageSpec("weight_to_gm", hbm_accesses=(write,), latency_ms=handoff_ms,
                              placement=(PipePlacement("mte3", paired_aiv),)),
                LeafStageSpec("weight_reload", hbm_accesses=(_read(die, unpacked_bytes, staged, staged, burst),),
                              placement=(PipePlacement("mte2_aic", units),)),
            )
    return _WeightStages(
        burst=burst, compulsory=compulsory, granule=granule, l2_capacity=l2_capacity, read=read, ub=ub,
        vector_stages=vector_stages, weight_ring=weight_ring, working_set=working_set,
    )


@dataclass(frozen=True, slots=True)
class _DenseIssue:
    """Actual MTE1/2 and Cube stages with setup and double-buffer limits."""

    cube: LeafStageSpec
    issued_m: int
    issued_n: int
    l0_bytes: int
    load: LeafStageSpec
    load_k: int
    load_setup_ms: float
    owner_waves: int
    read: LeafStageSpec
    scale_load: int
    schedule: Slot[ActiveCoreDoubleBufferSpec]
    wave: MatrixWave


def _dense_issue(
    launch: _DenseLaunch, operands: _DenseOperands, grid: _DenseGrid, weight: _WeightStages,
    traffic: _OperandTraffic,
) -> _DenseIssue:
    hw, arch, spec = launch.hw, launch.arch, launch.spec
    rows, precision = launch.rows, launch.precision
    a_bits, a_port, b_bits = operands.a_bits, operands.a_port, operands.b_bits
    b_port, banks, mixed_b = operands.b_port, operands.banks, operands.mixed_b
    issued_k, ma, nb = grid.issued_k, grid.ma, grid.nb
    quantum, splits, tile = grid.quantum, grid.splits, grid.tile
    units = grid.units
    read = weight.read
    issued_m = sum(_align(size, _FRACTAL) * count for size, count in _sizes(rows, tile.m))
    issued_n = sum(_align(size, _FRACTAL) * count for size, count in _sizes(spec.n, tile.n))
    a_load = banks * _packed(issued_m * nb * issued_k, a_bits)
    b_load = banks * _packed(issued_n * ma * issued_k, a_bits if mixed_b else b_bits)
    scale_strip = banks * 2 * _ceil(issued_k, 2 * _MX_GROUP)
    a_scales = scale_strip * issued_m * nb if operands.mx_a else 0
    scale_load = a_scales + (scale_strip * issued_n * ma if operands.mx_b else 0)
    l0_bytes = a_load + b_load + scale_load
    wave = matrix_wave((rows,) * banks, spec.n, tile.m, tile.n, len(units), grid.k_fractals, splits,
                       a_bits=a_bits, b_bits=a_bits if mixed_b else b_bits)
    owner_waves = wave.waves
    schedule: Slot[ActiveCoreDoubleBufferSpec] = EMPTY_SLOT
    if grid.buffered:
        read_rate = read.caps[0].max_rate * 1000
        double_buffer = _double_buffer(hw, arch, len(units), grid.panel_count,
                                       owner_waves, read_rate)
        lane_limit = matrix_copy_rate(hw, arch, len(units)) * wave.copy
        double_buffer = replace(
            double_buffer, mte_read_cap_bytes_per_s=min(double_buffer.mte_read_cap_bytes_per_s, lane_limit),
            dram_read_cap_bytes_per_s=min(double_buffer.dram_read_cap_bytes_per_s, lane_limit),
        )
        schedule = Slot.of(double_buffer)
        read = replace(
            read, caps=(PipeCapTerm("hbm_r", double_buffer.dram_read_cap_bytes_per_s / 1000),
                        PipeCapTerm("mte2_aic", double_buffer.mte_read_cap_bytes_per_s / 1000)),
        )
    load_k = min(tile.a * 8 // (_SLOTS * tile.m * a_bits),
                 tile.b * 8 // (_SLOTS * tile.n * (a_bits if mixed_b else b_bits)))
    load_setup_ms = (_SLOTS * owner_waves * hw.primitive_band("P02_load_data", "setup_ns").value_or(0.0)) / 1e6
    mte_cap = matrix_load_cap(hw, arch, len(units), a_bytes=a_load, b_bytes=b_load,
                              transpose_b=spec.transpose_b, scale_bytes=scale_load, transpose_a=spec.transpose_a,
                              fp4=a_bits == b_bits == 4, native_mx=bool(scale_load),
                              l0_fractions=() if grid.short_strip else wave.l0_fractions, scale_a_bytes=a_scales)
    if not grid.short_strip and not grid.buffered and wave.copy < 1:
        warm = matrix_copy_rate(hw, arch, len(units))
        read = replace(read, caps=(*read.caps, PipeCapTerm("mte2_aic", warm * wave.copy / 1000)))
    if grid.short_strip:
        a_read, b_read = traffic.a, traffic.b
        # The weight rows and activation rows are independent DMA strips
        # when B is transposed. Preserve the full strip's sector cost as a
        # partial tile is assigned to another owner.
        a_layout = a_port.storage_format if a_port else spec.layout_a
        b_layout = b_port.storage_format if b_port else spec.layout_b
        a_row = a_read.aligned_bytes / (rows * nb)
        b_col = b_read.aligned_bytes / (spec.n * ma)
        if a_read.aligned_bytes and a_layout == PhysicalLayout.ND.value and not spec.transpose_a:
            a_row = _operand(1, spec.k, 1, tile.k, a_bits, False, False).transfers(a_read.sector_bytes)
        if b_read.aligned_bytes and b_layout == PhysicalLayout.ND.value:
            b_col = (
                _operand(1, spec.k, 1, tile.k, b_bits, False, False).transfers(b_read.sector_bytes)
                if spec.transpose_b else
                spec.k * _align(_packed(tile.n, b_bits), b_read.sector_bytes) / tile.n
            )
        critical_read = _critical_operand_strip(
            rows, spec.n, tile, len(units), a_row, b_col, align=1,
        )
        if critical_read:
            read = replace(read, caps=(*read.caps, PipeCapTerm(
                "mte2_aic", matrix_copy_rate(hw, arch, 1) * (a_read.aligned_bytes + b_read.aligned_bytes)
                / (1000 * critical_read),
            )))
        critical_load = _critical_operand_strip(
            rows, spec.n, tile, len(units), a_bits * issued_k / 8, b_bits * issued_k / 8, align=_FRACTAL,
        )
        # Reserve MTE1 for issue as well as delivery. On Arch22 the A
        # and B events are reissued per K fractal of the narrow strip.
        panel_issues = _ceil(issued_k, load_k)
        issues: float = panel_issues
        if grid.arch22:
            issues += (_ceil(issued_k, quantum) - panel_issues) * grid.strip_share
        load_ms = critical_load * len(units) / mte_cap.max_rate + load_setup_ms * issues
        mte_cap = replace(mte_cap, max_rate=l0_bytes / load_ms)
    load = LeafStageSpec("load_l0", ResourceWorkTerms(mte1_bytes=l0_bytes), caps=(mte_cap,),
                         placement=(PipePlacement("mte1", units),), allocations=(
                             BufferAllocation("a_l1", "l1", tile.l1, units),
                             BufferAllocation("a_l0", "l0a", tile.a, units),
                             BufferAllocation("b_l0", "l0b", tile.b, units),
                         ), stage_role=StageRole.LOAD_L0)
    cube_share = wave.cube * len(units) / arch.aic_count
    if grid.persistent:
        cube_share = issued_m * issued_n / (arch.aic_count * owner_waves * tile.m * tile.n)
    cube_caps = (PipeCapTerm("aic", cube_share),)
    cube = LeafStageSpec("mmad", ResourceWorkTerms(aic_flops=((precision, 2 * banks * issued_m * issued_n * issued_k),)),
                         caps=cube_caps,
                         placement=(PipePlacement("aic", units),),
                         allocations=(BufferAllocation("partial_c", "l0c", tile.c, units),),
                         stage_role=StageRole.CUBE_COMPUTE)
    return _DenseIssue(
        cube=cube, issued_m=issued_m, issued_n=issued_n, l0_bytes=l0_bytes, load=load, load_k=load_k,
        load_setup_ms=load_setup_ms, owner_waves=owner_waves, read=read, scale_load=scale_load,
        schedule=schedule, wave=wave,
    )


@dataclass(frozen=True, slots=True)
class _DenseEpilogue:
    """Partial reduction, bias reads and the final store contract."""

    atomic_split_k: bool
    compulsory: int
    direct_ub: bool
    output_bytes: int
    output_port: TensorPortContract | None
    output_tile_ub_bytes: int
    reduce_aiv_units: Slot[tuple[int, ...]]
    setup_count: int
    stages: tuple[LeafStageSpec, ...]
    ub: int
    workspace: int
    write_bytes: int


def _dense_epilogue(
    launch: _DenseLaunch, operands: _DenseOperands, grid: _DenseGrid, weight: _WeightStages,
    issue: _DenseIssue,
) -> _DenseEpilogue:
    compulsory = weight.compulsory
    op, hw, arch = launch.op, launch.hw, launch.arch
    spec, rows = launch.spec, launch.rows
    a_port, b_port, banks = operands.a_port, operands.b_port, operands.banks
    die, mx, out_bits = operands.die, operands.mx, operands.out_bits
    splits, tile, units = grid.splits, grid.tile, grid.units
    burst, granule, ub = weight.burst, weight.granule, weight.ub
    read = issue.read
    output_port = op.output_ports[0] if op.output_ports else None
    output_bytes = output_port.physical_bytes if output_port and output_port.physical_bytes else _packed(banks * spec.m * spec.n, out_bits)
    output_bytes += output_port.scale_bytes if output_port else 0
    write_bytes = _align(output_bytes, burst)
    stages: tuple[LeafStageSpec, ...] = (read, *weight.vector_stages, issue.load, issue.cube)
    output_tile_ub_bytes = _packed(tile.m * tile.n, out_bits)
    aivs = set(launch.stream.aiv_core_partition or range(arch.aiv_count))
    paired_mix = (operands.mixed_b and not operands.weight_only or TileFeature.PAIRED_MIX.value in op.abi_binding.active_feature_flags) and all(
        {2 * owner, 2 * owner + 1} <= aivs for owner in units
    )
    avail_ub = arch.ub_bytes - arch.simt_ub_carveout_bytes - ub
    bmm_split_n = (grid.impl in {cann_symbols.TransposeBatchMatMul, NativeImplementation.TRANSPOSE_BATCH_MATMUL.value}
                   and arch.has_l0c_to_ub and _packed(spec.n, out_bits) > _BMM_SPLIT_N_BYTES
                   and _packed(spec.n, out_bits) % _BMM_SPLIT_N_BYTES != 0)
    direct_ub = bmm_split_n or (arch.has_l0c_to_ub and all(
        l0c_to_ub_legal(
            tile_m=_align(tm, _FRACTAL), tile_n=_align(tn, _FRACTAL), output_dtype=spec.output_dtype,
            output_tile_ub_bytes=_packed(_align(tm, _FRACTAL) * _align(tn, _FRACTAL), out_bits),
            available_ub_bytes=avail_ub,
            split_k=splits, paired_mix=paired_mix, inline_gm_post_ops=0,
        )
        for tm, _ in _sizes(rows, tile.m) for tn, _ in _sizes(spec.n, tile.n)
    ))
    epilogue_post_op = bool(mx and (mx.epilogue_activation != ActivationOp.NONE.value or mx.epilogue_quant_dtype))
    atomic_split_k = (
        splits > 1
        and spec.output_dtype in _FIXPIPE_ATOMIC_ADD_DTYPES
        and not (spec.has_bias or direct_ub or operands.mixed_b or epilogue_post_op)
    )
    workspace = max(
        op.workspace_bytes, weight.weight_ring,
        banks * rows * spec.n * splits * _ACCUMULATOR_BYTES if splits > 1 and not atomic_split_k else 0,
    )
    setup_count = issue.owner_waves * tile.output_parts
    reduce_aiv_units: Slot[tuple[int, ...]] = EMPTY_SLOT
    if splits > 1 and not atomic_split_k:
        aiv_pool = launch.stream.aiv_core_partition or tuple(range(arch.aiv_count))
        reduce_units = aiv_pool[:min(len(aiv_pool), _SLOTS * banks * grid.ma * grid.nb)]
        reduce_aiv_units = Slot.of(reduce_units)
        partial_bytes = banks * rows * spec.n * splits * _ACCUMULATOR_BYTES
        partial_dram = _align(partial_bytes, granule)
        resident = weight.working_set + partial_dram <= weight.l2_capacity
        misses = 0 if resident else partial_dram
        # Fixpipe publishes every FP32 partial before the AIV reduction can read it.
        partial_write = DirectionalHbmAccess(die, "write", partial_bytes, partial_dram, 0, misses,
                                             granule, misses, "fixpipe")
        partial_read = _read(die, partial_bytes, partial_dram, misses, granule, vector=True)
        cap, setup = matrix_fixpipe_terms(hw, arch, len(units), in_bytes=partial_bytes, out_bytes=partial_dram)
        cap = replace(cap, max_rate=cap.max_rate * issue.wave.output)
        sync_ms = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0) / 1e6
        stages += (LeafStageSpec("fixpipe_setup", latency_ms=setup * setup_count, keep_empty=True, stage_role=StageRole.FIXPIPE_SETUP),
                   LeafStageSpec("write_partials", ResourceWorkTerms(l2_bytes=partial_dram if resident else 0),
                                 hbm_accesses=(partial_write,), caps=(cap,),
                                 placement=(PipePlacement("fixpipe", units),)),
                   LeafStageSpec("split_k_barrier", latency_ms=sync_ms, keep_empty=True, stage_role=StageRole.SYNC))
        reduce_ops = (splits - 1 + spec.has_bias) * banks * rows * spec.n
        if spec.output_dtype not in {DTypeCode.FP32, DTypeAlias.FLOAT32.value}:
            reduce_ops += banks * rows * spec.n
        ub = max(ub, _ACCUMULATOR_BYTES * min(tile.n * tile.m, arch.ub_bytes // (2 * _ACCUMULATOR_BYTES)) * 2)
        stages += (LeafStageSpec("reduce_partials", ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", reduce_ops),)),
                                 hbm_accesses=(partial_read,),
                                 placement=(PipePlacement("aiv", reduce_units), PipePlacement("mte2_aiv", reduce_units)),
                                 allocations=(BufferAllocation("merge", "ub", ub, reduce_units),)),)
    if spec.has_bias:
        bias_port = _named_port(op.input_ports, "bias") or next((p for p in operands.data if p not in (a_port, b_port)), None)
        size = _gm_bytes(bias_port, bias_port.physical_bytes if bias_port is not None else _packed(spec.n, out_bits))
        if size:
            compulsory += size
            aligned = _align(size, granule)
            bias = _read(die, size, aligned, aligned, granule, operand_port=_port(bias_port, "bias"))
            stages = (replace(read, hbm_accesses=(*read.hbm_accesses, bias)), *stages[1:])
    return _DenseEpilogue(
        atomic_split_k=atomic_split_k, compulsory=compulsory, direct_ub=direct_ub,
        output_bytes=output_bytes, output_port=output_port, output_tile_ub_bytes=output_tile_ub_bytes,
        reduce_aiv_units=reduce_aiv_units, setup_count=setup_count, stages=stages, ub=ub,
        workspace=workspace, write_bytes=write_bytes,
    )


def _dense_store(
    launch: _DenseLaunch, operands: _DenseOperands, grid: _DenseGrid, weight: _WeightStages,
    issue: _DenseIssue, epilogue: _DenseEpilogue,
) -> tuple[tuple[LeafStageSpec, ...], int]:
    hw, arch, spec = launch.hw, launch.arch, launch.spec
    stream, rows = launch.stream, launch.rows
    banks = operands.banks
    short_strip, splits, units = grid.short_strip, grid.splits, grid.units
    burst = weight.burst
    issued_m, issued_n, wave = issue.issued_m, issue.issued_n, issue.wave
    atomic_split_k, direct_ub = epilogue.atomic_split_k, epilogue.direct_ub
    output_bytes, output_port = epilogue.output_bytes, epilogue.output_port
    output_tile_ub_bytes, reduce_aiv_units = epilogue.output_tile_ub_bytes, epilogue.reduce_aiv_units
    stages = epilogue.stages
    ub, write_bytes = epilogue.ub, epilogue.write_bytes
    pipe: Literal["mte3", "fixpipe"] = "mte3" if (splits > 1 and not atomic_split_k) or direct_ub else "fixpipe"
    store_logical = output_bytes * splits if atomic_split_k else output_bytes
    store_aligned = write_bytes * splits if atomic_split_k else write_bytes
    output = DirectionalHbmAccess(operands.die, "write", store_logical, store_aligned, 0, store_aligned, burst, store_aligned,
                                  pipe, operand_port=_port(output_port, "output"))
    nominal_write = arch.hbm_write_gbps * 1e9
    write_rate = min(nominal_write, hw.primitive_band("P01_datacopy", "hbm_write_bytes_per_s").value_or(nominal_write))
    if atomic_split_k:
        atomic_band = hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s")
        if atomic_band.found and atomic_band.value > 0:
            write_rate = min(write_rate, atomic_band.value)
    write_caps: tuple[PipeCapTerm, ...] = (PipeCapTerm("hbm_w", write_rate / 1000, rate_scope="chip_total"),)
    if atomic_split_k:
        # Unbiased Split-K (Arch22 MatMulV2/V3 MultiCoreSplitK, Arch35 MatMulV3 BasicSplitK)
        # accumulates directly into GM via AIC Fixpipe atomic add with zero AIV stages.
        cap, setup = matrix_fixpipe_terms(
            hw, arch, len(units),
            in_bytes=banks * issued_m * issued_n * splits * _ACCUMULATOR_BYTES,
            out_bytes=store_aligned,
        )
        cap = replace(cap, max_rate=cap.max_rate * wave.output)
        if hw.soc_arch == DeviceArch.A5.value and spec.n % _FIXPIPE_N_ALIGN:
            cap = replace(cap, max_rate=cap.max_rate * _FIXPIPE_UNALIGNED_SHARE)
        aic_sync = hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns")
        if not aic_sync.found:
            aic_sync = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns")
        sync_ms = aic_sync.value_or(0.0) / _NS_PER_MS
        stages += (LeafStageSpec("split_k_barrier", latency_ms=sync_ms, keep_empty=True, stage_role=StageRole.SYNC),
                   LeafStageSpec("fixpipe_setup", latency_ms=setup * epilogue.setup_count, keep_empty=True, stage_role=StageRole.FIXPIPE_SETUP))
        write_caps += (cap,)
    elif splits == 1:
        out_fixpipe_bytes = output_bytes if direct_ub else write_bytes
        # Fixpipe reads the issued L0C fractals and crops the M/N tails on
        # the destination side. The GM store carries only the output rows.
        cap, setup = matrix_fixpipe_terms(hw, arch, len(units), in_bytes=banks * issued_m * issued_n * _ACCUMULATOR_BYTES,
                                    out_bytes=out_fixpipe_bytes)
        cap = replace(cap, max_rate=cap.max_rate * wave.output)
        issue_ms = 0.0
        if short_strip:
            # The controller starts one strip per owner. Its descriptor
            # prologue is reused over subsequent tile waves.
            issue_ms = setup * (_DEFAULT_TILE_MN // _FRACTAL)
            if grid.arch22:
                issue_ms += hw.primitive_band("P13_crosscore_sync", "mode0_aic_barrier_ns").value_or(0.0) / 1e6
            else:
                # Arch35 starts both banks of the operand and output slots.
                issue_ms += setup * _SLOTS * _SLOTS
            issue_ms *= grid.strip_share
            critical = matrix_critical_tile_area(rows, spec.n, grid.tile.m, grid.tile.n, len(units))
            critical_output = _packed(critical, operands.out_bits)
            cap, _ = matrix_fixpipe_terms(hw, arch, 1, in_bytes=critical * _ACCUMULATOR_BYTES,
                                   out_bytes=critical_output)
            cap = replace(cap, max_rate=cap.max_rate * out_fixpipe_bytes / critical_output)
        if hw.soc_arch == DeviceArch.A5.value and spec.n % _FIXPIPE_N_ALIGN:
            cap = replace(cap, max_rate=cap.max_rate * _FIXPIPE_UNALIGNED_SHARE)
        stages += (LeafStageSpec("fixpipe_setup", latency_ms=setup * epilogue.setup_count + issue_ms,
                                 placement=(PipePlacement("fixpipe", units),) if short_strip else (),
                                 keep_empty=True, stage_role=StageRole.FIXPIPE_SETUP),)
        if direct_ub:
            ub += output_tile_ub_bytes
            if ub > arch.ub_bytes - arch.simt_ub_carveout_bytes:
                raise ModelingError("matrix_output_ub_capacity")
            stages += (LeafStageSpec("fixpipe_to_ub", ResourceWorkTerms(fixpipe_bytes=out_fixpipe_bytes),
                                     caps=(cap,), placement=(PipePlacement("fixpipe", units),),
                                     allocations=(BufferAllocation("output_ub", "ub", output_tile_ub_bytes),)),)
        else:
            write_caps += (cap,)
    if not (direct_ub and output_port and output_port.onchip_ub_resident):
        store_placement: tuple[PipePlacement, ...] = (
            (PipePlacement("fixpipe", units),) if pipe == TransferPipe.FIXPIPE.value else
            (PipePlacement("mte3", matrix_paired_aivs(stream, arch, units, both=True)),) if direct_ub else
            (PipePlacement("mte3", reduce_aiv_units.value),) if reduce_aiv_units.present and reduce_aiv_units.value else ()
        )
        stages += (LeafStageSpec("store", hbm_accesses=(output,), caps=write_caps,
                                placement=store_placement,
                                stage_role=StageRole.RESULT_STORE),)
    return stages, ub


@dataclass(frozen=True, slots=True)
class DenseMatrixLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        abi = op.validate_executable_abi()
        if op.family != MATRIX_DESCRIPTOR.family_name or abi.implementation_id not in MATRIX_DESCRIPTOR.owned_implementation_ids:
            raise ValueError(f"leaf_descriptor_binding_mismatch:{op.occurrence_key}:{abi.implementation_id}")
        if op.spec.kind != "matrix" or op.spec.grouped.present or op.hccl_group.present:
            raise ValueError(f"dense_matrix_binding_invalid:{op.occurrence_key}")
        spec = op.spec
        if not hw.microarch.present:
            raise ValueError("matrix_microarchitecture_required")
        arch = hw.microarch.value
        if min(spec.m, spec.n, spec.k, spec.padded_m, spec.tile_m, spec.tile_n, spec.tile_k) < 0 or spec.split_k < 1:
            raise ValueError(f"matrix_geometry_invalid:{op.occurrence_key}")
        dtype = "hf32" if spec.is_hf32 else _ALIASES.get(spec.compute_dtype, spec.compute_dtype)
        precision = next((candidate for candidate in _PRECISIONS if candidate == dtype), None)
        if precision is None:
            raise ValueError(f"native_compute_mode_unsupported:matrix:{dtype}")
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
        capture = op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "device_kernel"))
        rows = max(spec.m, spec.padded_m)
        stages, waves, delta, shipping, double_buffer, compulsory, elapsed_copy = (
            self._stages(op, hw, arch, spec, stream, rows, precision) if rows and spec.n and spec.k else
            ((), (), MemoryFootprintDelta(), EMPTY_SLOT, EMPTY_SLOT, 0, False)
        )
        work = matrix_sum_work(stages, precision)
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "MIX" if work.total_aiv_ops or work.mte3_bytes else "AIC" if stages else "LAUNCH", capture,
            _bound(compulsory, spec, precision, hw, arch, stores=any(stage.stage_role is StageRole.RESULT_STORE for stage in stages)),
            hw.primitive_binding.manifest_sha256, abi.upstream_source_ref,
        )
        floor = LowerBoundFloor()
        if double_buffer.present:
            buffer = double_buffer.value
            invocation_ms = next(
                (entry.floor_ms for entry in reversed(arch.invocation_floor_entries)
                 if entry.invocation_class.value == "cube"),
                0.0,
            )
            startup_ms = buffer.first_miss_rtt_ns / 1e6 if work.hbm_read_bytes else 0.0
            if elapsed_copy and buffer.dram_read_cap_bytes_per_s < buffer.mte_read_cap_bytes_per_s:
                # A saturated 2D copy already includes first service in P01.
                # Otherwise retain the cold ramp of this active-core subset.
                invocation_ms = max(invocation_ms, startup_ms)
                startup_ms = 0.0
            floor = LowerBoundFloor(minimum_ms=max(invocation_ms, lineage.theoretical_bound.l_star_us / 1000),
                                    setup_ms=startup_ms, provenance="hardware_invocation")
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "periodic_waves" if waves else "dag",
            work, lineage, stream, op.output_ports,
            stages=() if waves else stages,
            sync_edges=() if waves else tuple(SyncEdge(a.stage_id, b.stage_id) for a, b in pairwise(stages)),
            tile_waves=waves, floor=floor, shipping_tiling=shipping, double_buffer=double_buffer,
            memory_delta=replace(delta, hbm_read_bytes=int(work.hbm_read_bytes), hbm_write_bytes=int(work.hbm_write_bytes),
                                 l2_hit_bytes=sum(access.hit_bytes for stage in stages for access in stage.hbm_accesses),
                                 l2_miss_bytes=int(work.hbm_read_bytes)),
            useful_flops=Metric.present(((precision, 2 * spec.batch_groups * spec.m * spec.n * spec.k),) if stages else ()),
        )

    def _stages(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
                spec: MatrixKernelSpec, stream: StreamOverlapContract, rows: int,
                precision: ComputePrecision) -> tuple[
                    tuple[LeafStageSpec, ...], tuple[TileWaveSpec, ...], MemoryFootprintDelta,
                    Slot[ShippingTilingSpec], Slot[ActiveCoreDoubleBufferSpec], int, bool,
                ]:
        launch = _DenseLaunch(op, hw, arch, spec, stream, rows, precision)
        operands = _dense_operands(launch)
        grid = _dense_grid(launch, operands)
        traffic = _dense_reads(launch, operands, grid)
        weight = _dense_weight_stages(launch, operands, grid, traffic)
        issue = _dense_issue(launch, operands, grid, weight, traffic)
        epilogue = _dense_epilogue(launch, operands, grid, weight, issue)
        stages, ub = _dense_store(launch, operands, grid, weight, issue, epilogue)
        a_port, b_port = operands.a_port, operands.b_port
        issued_k, splits, tile = grid.issued_k, grid.splits, grid.tile
        units = grid.units
        cube, load, load_k = issue.cube, issue.load, issue.load_k
        load_setup_ms, read = issue.load_setup_ms, issue.read
        waves: tuple[TileWaveSpec, ...] = ()
        # Each resident L0 K iteration issues an A and a B LoadData,
        # including the last partial panel.
        if not (grid.buffered or issue.scale_load):
            load_setup_ms = 0.0
        stage_links = any(event.wait_stage for event in stream.wait_events) or any(
            event.signal_stage for event in stream.signal_events
        )
        if grid.short_strip and not stage_links:
            # The K ring is a single steady-state reservation. A and B
            # transfers, LoadData issue and MMAD overlap on independent pipes.
            # Keeping their full byte counts also avoids redistributing sector
            # padding into an artificial slow last panel.
            pipeline = replace(
                load, stage_id="matmul_strip", work=replace(cube.work, mte1_bytes=issue.l0_bytes),
                caps=read.caps + load.caps + cube.caps,
                placement=read.placement + load.placement + cube.placement,
                allocations=load.allocations + cube.allocations, hbm_accesses=read.hbm_accesses,
                stage_role=StageRole.WORK,
            )
            stages = (pipeline, *stages[3:])
        elif not stage_links:
            # Complete K panels use every split owner. The final phase owns
            # the exact residual work and is the only one to publish results.
            full_k = grid.panel_k * splits
            waves = matrix_panel_waves(stages, units[0], grid.panel_count, full_k, issued_k,
                                       load_setup_ms=load_setup_ms, load_k=load_k * splits)
        elif load_setup_ms:
            stages = tuple(replace(stage, latency_ms=load_setup_ms * _ceil(issued_k, load_k * splits))
                           if stage is load else stage for stage in stages)
        tiling = ShippingTilingSpec(
            tile.m, tile.n, tile.k, splits, len(units),
            layout_a=a_port.storage_format if a_port else spec.layout_a,
            layout_b=b_port.storage_format if b_port else spec.layout_b,
            evidence_ref=op.abi_binding.upstream_source_ref or op.abi_binding.implementation_id,
        )
        delta = MemoryFootprintDelta(workspace_peak_bytes=epilogue.workspace, l1_peak_bytes=tile.l1,
            l0a_peak_bytes=tile.a, l0b_peak_bytes=tile.b, l0c_peak_bytes=tile.c, ub_peak_bytes=ub,
            l2_working_set_bytes=weight.working_set)
        return stages, waves, delta, Slot.of(tiling), issue.schedule, epilogue.compulsory, traffic.elapsed_copy

    @staticmethod
    def _operands(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec,
                  spec: MatrixKernelSpec, rows: int, tile: _Tile, ma: int, nb: int,
                  units: tuple[int, ...], a_port: TensorPortContract | None, b_port: TensorPortContract | None,
                  a_bits: int, b_bits: int, scale_a: int, scale_b: int, mixed_b: bool, *,
                  auto_tile: bool, buffered: bool, scale_a_name: Slot[PortName], scale_b_name: Slot[PortName],
                  offset_port: TensorPortContract | None,
                  ) -> _OperandTraffic:
        die = op.occurrence_key[2]
        granule = arch.l2_sector_bytes
        burst = arch.hbm_burst_granule_bytes
        banks = spec.batch_groups
        bypass = spec.l2_weight_cache_disable or ma == 1
        weight_granule = burst if bypass else granule
        a_nz = (a_port.storage_format if a_port else spec.layout_a) in _NZ
        b_layout = b_port.storage_format if b_port else spec.layout_b
        b_nz = b_layout in _NZ
        # Each BMM bank has its own KxN weight and its own 16-row Cube
        # tail. ND activation reads and output stores crop the padded rows.
        a = _operand(rows if a_nz else spec.m, spec.k, tile.m, tile.k, a_bits, a_nz, spec.transpose_a)
        bk, bn = (_align(spec.k, tile.quantum), _align(spec.n, _FRACTAL)) if banks > 1 else (spec.k, spec.n)
        b = _operand(bk, bn, tile.k, tile.n, b_bits, b_nz, spec.transpose_b)
        a_gm, b_gm = _gm_bytes(a_port, a.logical_bytes), _gm_bytes(b_port, b.logical_bytes)
        a_copy = banks * a.transfers(granule) if a_gm else 0
        b_copy = banks * b.transfers(weight_granule) if b_gm else 0
        l2_capacity = int(arch.l2_bytes * arch.l2_effective_fraction) if hw.l2_service_bytes_per_s > 0 else 0
        a_unique = banks * _align(a_gm, granule)
        b_unique = b_copy if bypass else banks * _align(b_gm, granule)
        offset_bytes = _gm_bytes(offset_port, offset_port.physical_bytes) if offset_port else 0
        a_bytes = a_unique + _align(scale_a, granule)
        b_bytes = b_unique + _align(scale_b, weight_granule) + _align(offset_bytes, weight_granule)
        a_strip = _align(_ceil(a_bytes * min(tile.m, rows), rows * banks), granule)
        b_strip = _align(_ceil(b_bytes * min(tile.n, spec.n), spec.n * banks), weight_granule)
        if a_strip + (0 if bypass else b_strip) > l2_capacity:
            a_unique, b_unique = a_copy, b_copy
        deepgemm = op.abi_binding.implementation_id.startswith("deepgemm_ascend.")
        if deepgemm and not (auto_tile or bypass) and min(4, ma) * a_strip + min(8, nb) * b_strip <= l2_capacity:
            # 4x8 persistent swizzle reuses each A panel across N and B across M within the superrow.
            a_groups, b_groups = _ceil(nb, 8), _ceil(ma, 4)
        else:
            a_groups, b_groups = _reload_groups(
                a_bytes, b_bytes, a_strip, b_strip, ma, nb, l2_capacity, bypass=bypass,
                persistent_owners=len(units) if auto_tile and deepgemm else 0,
            )
        working_set = a_bytes + (0 if bypass else b_bytes)
        a_access = _read(die, banks * a_gm * nb, a_copy * nb, a_unique * a_groups, granule,
                         operand_port=_port(a_port, "x"))
        # An addressable cache-disabled B still performs a streaming tag
        # lookup. A true bypass never reaches the shared admission ledger.
        tag_bypass = spec.l2_weight_cache_disable and b_port is None
        b_access = _read(die, banks * b_gm * ma, b_copy * ma, b_unique * b_groups, weight_granule,
                         bypass=tag_bypass, vector=mixed_b, operand_port=_port(b_port, "weight"))
        scale_access = tuple(
            _read(die, size * copies, _align(size, sector) * copies, _align(size, sector) * groups,
                  sector, bypass=skip, vector=vec, operand_port=port)
            for size, copies, groups, sector, skip, vec, port in (
                (scale_a, nb, a_groups, granule, False, False, scale_a_name),
                (scale_b, ma, b_groups, weight_granule, tag_bypass, mixed_b, scale_b_name),
                (offset_bytes, ma, b_groups, weight_granule, tag_bypass, mixed_b, _port(offset_port, "antiquant_offset")),
            ) if size
        )
        nominal_read = arch.hbm_read_gbps * 1e9
        read_rate = min(nominal_read, hw.primitive_band("P01_datacopy", "hbm_read_bytes_per_s").value_or(nominal_read))
        if mixed_b:
            aiv_dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aiv_dram"), 0.0)
            if aiv_dram > 0:
                read_rate = min(read_rate, aiv_dram)
        else:
            cold = hw.cold_aic_hbm_bw(len(units))
            if cold.found:
                read_rate = min(read_rate, cold.value)
            else:
                aic_dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aic_dram"), 0.0)
                if aic_dram > 0:
                    read_rate = min(read_rate, aic_dram)
        row = _packed(b.tile_cols, b_bits)
        stride = _packed(b.cols, b_bits)
        line = arch.l2_line_bytes
        # Whole or line-aligned rows beyond L2 capacity can sustain blocked
        # P01 bandwidth. Only an explicit bypass disables that stream.
        streaming = (auto_tile and buffered and spec.transpose_b and b_layout == PhysicalLayout.ND.value
                     and not spec.l2_weight_cache_disable and b_bytes > l2_capacity > 0 and (row == stride or (row % line == 0 and stride % line == 0)))
        weight_rate = read_rate
        if not streaming:
            if not mixed_b and (buffered or (auto_tile and (bypass or (deepgemm and ma <= _SLOTS and nb > ma)))):
                dram = next((rate for mode, rate in arch.service_mode_rates_per_s if mode == "mte2_aic_dram"), read_rate)
                read_rate = min(read_rate, dram)
            weight_rate = read_rate
            measured = _strided_rate(hw, row, stride, bypass=spec.l2_weight_cache_disable)
            if measured is not None and measured > 0 and b_access.miss_bytes:
                # P01 reports logical bytes per cold traversal. Convert
                # only the sectors reaching DRAM, excluding L2 replays.
                cold_payload = banks * b.logical_bytes * b_groups
                weight_rate = min(read_rate, measured * b_access.miss_bytes / cold_payload)
        elapsed_copy = False
        if buffered and not streaming and spec.transpose_b and b_layout == PhysicalLayout.ND.value and b_access.miss_bytes:
            # L2 replays on later M tiles cannot dilute the first cold strip.
            first, striped = _cold_strip_rates(hw, spec.n, tile.n, len(units), read_rate, weight_rate)
            elapsed_copy = hw.soc_arch in {DeviceArch.A2.value, DeviceArch.A3.value} and not spec.l2_weight_cache_disable and weight_rate < first
            other = a_access.miss_bytes + sum(p.miss_bytes for p in scale_access)
            first_a = a_access.miss_bytes * min(tile.m, rows) / (rows * a_groups)
            total_s = max(other / read_rate, first_a / first) + b_access.miss_bytes / striped
            read_rate = (other + b_access.miss_bytes) / total_s
        else:
            read_rate = weight_rate
        converts = any(layout_producer(layout, port) == "mte2_nd2nz_on_copy"
                       for layout, port in ((spec.layout_a, a_port), (spec.layout_b, b_port)))
        read = LeafStageSpec("load_operands_nd2nz" if converts else "load_operands",
                             hbm_accesses=tuple(x for x in (a_access, b_access, *scale_access) if x.logical_bytes),
                             caps=(PipeCapTerm("hbm_r", read_rate / 1000, rate_scope="chip_total"),),
                             placement=(PipePlacement("mte2_aic", units),))
        compulsory = banks * (a_gm + b_gm) + scale_a + scale_b + offset_bytes
        return _OperandTraffic(read, a_access, b_access, working_set, l2_capacity, compulsory, elapsed_copy)


MATRIX_DESCRIPTOR = LeafKernelDescriptor(
    "matrix", frozenset({"matrix"}),
    frozenset({
        *_DENSE_MATMUL_IMPLEMENTATIONS, "torch_npu.npu_transpose_batchmatmul", cann_symbols.TransposeBatchMatMul,
        cann_symbols.WeightQuantBatchMatmulV2,
        *(f"deepgemm_ascend.{variant}_{layout}" for variant in ("bf16_gemm", "fp8_fp4_gemm")
          for layout in ("nt", "nn", "tn", "tt")),
    }),
    DenseMatrixLeaf(),
    declared_feature_flags=frozenset({"local_projection_tp", "weight_nz_mode"}),
    upstream_sources=("ops-nn/matmul/mat_mul_v3", "ops-nn/matmul/weight_quant_batch_matmul_v2",
                      "ops-nn/matmul/transpose_batch_mat_mul", "catlass/gemm"),
)
