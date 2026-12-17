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
from math import prod
from numbers import Integral
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import DieMicroarchSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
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
    PipePlacement,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.op_enums import (
    AccessDirection,
    ActivationOp,
    BindingOrigin,
    DeviceArch,
    ExpertGroupEncoding,
    NativeImplementation,
    OperandName,
    TilingTag,
    TransferPipe,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.physical_plan import (
    GMM_ACTIVATION_SCALE_PORTS,
    GMM_WEIGHT_SCALE_PORTS,
    KernelVariant,
    PhysicalKernelOp,
    PhysicalPort,
    PlanCaptureMode,
    ScaleFormat,
    estimated_group_rows,
    invocation_tensor_scale_demand,
)
from mindie_agent.sim.ir.physical_plan import zipf_active_experts as zipf_active_experts
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import (
    matrix_fixpipe_terms,
    matrix_paired_aivs,
)
from mindie_agent.sim.prediction.operators.vector.leaf import (
    vector_program_ub_peak,
    vector_term_stages,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import operator_choice

from .panels import (
    _A5_INT4_TILE_K,
    _ACCUMULATOR_BYTES,
    _CUBE_FRACTAL_MN,
    _CUBE_TILE_N,
    _FP32_BYTES,
    _GROUPED_TAIL_N_GRANULE,
    _HALF_TILE_M,
    _LEGACY_TILE_M,
    _MX_BITS,
    _MX_SCALE_BLOCK,
    _NZ_LAYOUTS,
    _PING_PONG_SLOTS,
    _S8S4_GROUP_K,
    ExpandedInt4,
    _align,
    _Antiquant,
    _bits,
    _ceildiv,
    _dtype,
    _matrix_work,
    _PostInputs,
    _row_bytes,
    _weight_dtype,
)
from .pipeline import (
    _A8W4_K_UNIT,
    _DEQUANT_UB_LINE_BYTES,
    _MAX_PANEL_PIPELINE_BATCHES,
    _MSD_SHORT_M,
    _OPS_PER_TFLOP,
    _PARTIAL_BYTES,
    _PRECISIONS,
    _bank_bytes,
    _emit_matrix_pipeline,
    _expert_load,
    _expert_service_rates,
    _ExpertPlan,
    _GmmGraph,
    _GmmLaunch,
    _GmmPath,
    _GmmPorts,
    _GmmUsage,
    _panel_pipeline,
    _prepare_experts,
    _publish_partials,
    _read,
    _sync_all,
    _write,
)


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
_SUPPORTED_ABIS = MappingProxyType({
    "grouped_gemm": frozenset({
        cann_symbols.GroupedMatmul, cann_symbols.GroupedMatmulV4, cann_symbols.GroupedMatmulV5, cann_symbols.GroupedMatmulWeightNz,
    }),
    "catlass_grouped_gemm_bf16": frozenset({"catlass::gemm::BlockMmad"}),
    GROUPED_SITU_IMPLEMENTATION: frozenset({"_C_ascend.grouped_matmul_situ_quant_weight_nz", GROUPED_SITU_IMPLEMENTATION}),
    **dict.fromkeys(GROUPED_SWIGLU_IMPLEMENTATIONS, _FUSED_SYMBOLS),
    **dict.fromkeys(DEQUANT_SWIGLU_IMPLEMENTATIONS, _DEQUANT_SYMBOLS),
})
_DEQUANT_CAST_OPS_PER_OUTPUT = 2  # INT32->FP32 cast on both gate and up halves.
_GROUP_OFFSET_OPS = 3  # A, B and C offsets per live group.
# GMMTiling::FindBestSingleNPertoken and NZ MX use fixed per-owner panel sizes.
# CountMaxDim reserves one channel scale vector for each branch plus output.
_DEQUANT_HOST_RESERVED_BYTES = 1024
_DEQUANT_SCALE_COLUMNS = 3
_DEQUANT_GUARD_ELEMENTS = _DEQUANT_UB_LINE_BYTES // _ACCUMULATOR_BYTES
_DEQUANT_PACK_WIDTHS = (2048, 4096)
_DEQUANT_PACK_ELEMENTS = 4096 * 4
_MSD_CORRECTION_OPS = 3  # Fused SwiGLU already accounts for scaling and narrowing.
_MSD_SHORT_BASE_M = 64
_MSD_SHORT_BASE_N = 512
_MSD_VECTOR_K = 256
_MSD_CV11_MAX_M = 128
_MSD_CV11_MAX_BANKS = 4
_MSD_CV11_MAX_AXIS = 8192
_SWIGLU_ROW_QUANT_OPS = 4
_DEFAULT_ANTIQ_GROUP_K = 32
_EPILOGUE_VECTOR_LANES = 16
_EPILOGUE_FRAGMENT_BYTES_PER_LANE = 12  # FP32 gate, value and output.
_A8W4_MSD_MAX_K = 18432  # Arch22 MSD UB pre-process row ceiling.
_FP8_BLOCK_QUANT_K = 128  # Arch35 128x128 block-quant K group extent.
_FP8_DTYPES = frozenset({DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2})
_BIAS_PORT_NAMES = frozenset({"bias", "biases"})
_TOKEN_SCALE_PORT_NAMES = (*GMM_ACTIVATION_SCALE_PORTS, "expanded_scale", "dynamic_scales")
_OFFSET_PORT_NAMES = ("antiquant_offset", "weight_zero_point", "weight_offset", "offset")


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


def _weight_antiquant(op: PhysicalKernelOp, spec: MatrixKernelSpec, epilogue: MxQuantEpilogueParams) -> _Antiquant:
    scale = next((p for p in op.input_ports if p.port_name in GMM_WEIGHT_SCALE_PORTS and p.payload_bytes), None)
    offset = next((p for p in op.input_ports if p.port_name in _OFFSET_PORT_NAMES and p.payload_bytes), None)
    weight = next((p for p in op.input_ports if p.port_name in {PhysicalPort.WEIGHT.value, PhysicalPort.WEIGHTS.value, OperandName.X2.value, PhysicalPort.W.value}), None)
    group_size = epilogue.weight_scale_group_size or (scale.scale_group_size if scale else 0)
    if weight and not group_size:
        group_size = weight.scale_group_size
    if group_size < 0:
        raise ModelingError("grouped_int4_invalid_group_size")
    integer = spec.dtype_a in {DTypeCode.INT4, DTypeCode.INT8}
    if scale and len(scale.logical_shape) == 3:
        _, first, last = scale.logical_shape
        groups = first if last == spec.n else last if first == spec.n else 0
        if integer and groups <= 0:
            raise ModelingError("grouped_int4_weight_scale_axis_mismatch")
        if groups and group_size and _ceildiv(spec.k, group_size) != groups:
            raise ModelingError("grouped_int4_weight_scale_group_mismatch")
        if groups > 1 and not group_size:
            if spec.k % groups:
                raise ModelingError("grouped_int4_weight_scale_group_size_required")
            group_size = spec.k // groups
    if integer:
        if offset and len(offset.logical_shape) == 3:
            _, first, last = offset.logical_shape
            count = _ceildiv(spec.k, group_size or spec.k)
            if (first, last) not in {(count, spec.n), (spec.n, count)}:
                raise ModelingError("grouped_int4_weight_offset_group_mismatch")
        # The device consumes uint64 bit patterns even for FP32 checkpoint
        # scales. An explicit tensor or a bound scale plane owns its storage.
        return _Antiquant(group_size, scale.dtype if scale else DTypeCode.INT64, offset.dtype if offset else "")
    scale_dtype = epilogue.weight_scale_dtype or spec.weight_scale_format or (
        scale.dtype if scale else weight.scale_dtype if weight else "")
    if not scale_dtype and not op.input_ports and not spec.mx_quant.present:
        # Shape-only A16W4 replay assumes the group-32 scale plane used by
        # the CANN ND KN example across layouts. A single group is per-channel.
        group_size = _DEFAULT_ANTIQ_GROUP_K if spec.k > _DEFAULT_ANTIQ_GROUP_K else 0
        scale_dtype = spec.dtype_a
    return _Antiquant(group_size, scale_dtype, offset.dtype if offset else "")


def _operand_port(ports: tuple[TensorPortContract, ...], *names: str) -> Slot[PortName]:
    return next((Slot.of(PortName(name)) for name in names if any(port.port_name == name for port in ports)), EMPTY_SLOT)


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


_SWIGLU_WS_BYTES = 64 * 1024 * 1024
_DEQUANT_AIV_LIMIT = 36
_DEQUANT_FULL_WIDTH = 5120
_DEQUANT_BARRIERS = 16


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


def _gmm_path(op: PhysicalKernelOp, arch: DieMicroarchSpec, spec: MatrixKernelSpec, *,
              fused: bool, live: int, group_count: int, mx: bool, epilogue: MxQuantEpilogueParams) -> _GmmPath:
    names = tuple(name.lower() for name in op.abi_binding.device_kernel_expansion)
    w4a8 = spec.dtype_a == DTypeCode.INT8 and spec.dtype_b == DTypeCode.INT4
    a4w4 = spec.dtype_a == spec.dtype_b == DTypeCode.INT4 and not fused
    bias_port = next((p for p in op.input_ports if p.port_name in _BIAS_PORT_NAMES), None)
    has_nonempty_bias = spec.has_bias or (bias_port is not None and bias_port.payload_bytes > 0)
    with_offset = any(
        p.port_name in _OFFSET_PORT_NAMES and p.payload_bytes > 0 for p in op.input_ports
    )
    # No tuningConfig is carried by MatrixKernelSpec. At the ordinary
    # tuningConfig=0 entry the host's aspect-ratio predicate is unconditional.
    avg_m = live // group_count if group_count else 0
    msd_tiling = (
        group_count > 0
        and spec.k > 0
        and spec.k % _A8W4_K_UNIT == 0
        and spec.k <= _A8W4_MSD_MAX_K
        and has_nonempty_bias
    )
    msd = w4a8 and not arch.has_ub_to_l1 and (fused or any("msd" in name for name in names) or msd_tiling)
    # Only the explicit VECTOR_DEQUANT kernel consumes each half partial
    # on AIV. Never infer the tuned template from a whitelist of model shapes.
    msd_vector = msd and not fused and any(
        TilingTag.MSD_VECTOR_DEQUANT.value in name or TilingTag.MSDCOMPUTENEW.value in name for name in names
    )
    if msd_vector and with_offset:
        raise ModelingError("grouped_msd_vector_dequant_excludes_offset")
    msd_cv11 = (msd and not fused and not msd_vector and avg_m <= _MSD_CV11_MAX_M
                and group_count <= _MSD_CV11_MAX_BANKS and max(spec.n, spec.k) <= _MSD_CV11_MAX_AXIS)
    mx_cast = mx and _bits(spec.dtype_a) == 8 and _bits(spec.dtype_b) == 4
    # The V310 NZ controller distributes bit expansion and B scales over
    # AIV pairs. Explicit ASW and Tensor API variants own their own tiling.
    mx_resplit = (
        mx_cast and not fused and spec.layout_b in _NZ_LAYOUTS and spec.transpose_b and not spec.transpose_a
        and not (spec.tile_m or spec.tile_n or spec.tile_k or epilogue.l1_k_tile)
        and not (spec.grouped.value.base_m or spec.grouped.value.base_n)
        and not any(TilingTag.ASW.value in name or TilingTag.TENSORAPI.value in name or TilingTag.TENSOR_API.value in name
                    or (TilingTag.ALIGNED.value in name and TilingTag.UNALIGNED.value not in name) for name in names)
    )
    paired_gate = fused and arch.has_l0c_to_ub
    tensor_api = paired_gate and any("tensorapi" in name or "tensor_api" in name for name in names)
    has_act_scale = (
        bool(spec.activation_scale_format)
        or any(p.port_name in _TOKEN_SCALE_PORT_NAMES for p in op.input_ports)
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
            a4w4 or (spec.dtype_a == DTypeCode.INT8 and (w4a8 or has_act_scale))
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
        msd=msd, msd_vector=msd_vector, msd_cv11=msd_cv11,
        unpack_bank=(w4a8 and not msd) or (a4w4 and arch.has_ub_to_l1), a4w4=a4w4, mx_cast=mx_cast,
        mx_resplit=mx_resplit,
        paired_gate=paired_gate, tensor_api=tensor_api, mixed_output=mixed,
        aligned_cast=mx_cast and any(TilingTag.ALIGNED.value in name and TilingTag.UNALIGNED.value not in name for name in names),
        strips=strips, workspace=workspace, k_groups=k_groups, fp8_block_k=fp8_block_k, has_nonempty_bias=has_nonempty_bias,
    )


def _group_descriptor(
    group: GroupedMatrixParams, rows: tuple[int, ...], active: int,
    inputs: tuple[TensorPortContract, ...], spec: MatrixKernelSpec,
) -> tuple[int, int]:
    """Return descriptor bytes and integer operations before the first tile.

    A runtime group list can have a producer without any host histogram.
    MC2 publishes cumulative endpoints by default (token_dispatcher.py,
    _get_expert_token_nums_type). W4A8 uses counts, directly or through
    _maybe_convert_group_list. An explicit input encoding always wins.
    """
    port = next((p for p in inputs if p.port_name in {OperandName.GROUP_LIST.value, OperandName.GROUP_LIST_CAMEL.value, OperandName.GROUP_INDEX.value}), None)
    encoding = group.group_list_type
    if encoding == ExpertGroupEncoding.NONE.value and port is not None and port.producer_port_name == OperandName.EXPERT_TOKEN_NUMS.value:
        encoding = "count" if spec.dtype_a == DTypeCode.INT8 and spec.dtype_b == DTypeCode.INT4 else "cumsum"
    if not rows or (encoding == ExpertGroupEncoding.NONE.value and len(rows) == 1 and port is None):
        return 0, 0
    indexed = encoding == ExpertGroupEncoding.KEY_VALUE.value
    words = len(group.group_list) if group.group_list else (2 * active if indexed else len(rows))
    word_bytes = _row_bytes(1, _bits(DTypeCode.INT64))
    if port is not None:
        if port.dtype not in {DTypeCode.INT32, DTypeCode.INT64}:
            raise ModelingError(f"grouped_matrix_invalid_descriptor_dtype:{port.dtype}")
        word_bytes = _row_bytes(1, _bits(port.dtype))
        if prod(port.logical_shape) < words:
            raise ModelingError(f"grouped_matrix_descriptor_too_short:{port.logical_shape}:{words}")
    entries = words // 2 if indexed else words
    # Test every entry, subtract the preceding endpoint for cumulative
    # lists, and compute A, B and C offsets only for live experts.
    # A fused producer can already have the list in UB. Offset arithmetic
    # is still required even when there is no descriptor DMA.
    transfer = 0 if port is not None and port.onchip_ub_resident else words * word_bytes
    return transfer, entries * (1 + (encoding == ExpertGroupEncoding.CUMSUM.value)) + _GROUP_OFFSET_OPS * active


def _msd_tiles(spec: MatrixKernelSpec, group: GroupedMatrixParams, rows: tuple[int, ...],
               vector: bool) -> MatrixKernelSpec:
    """Arch22 host selects the short-M block before doubling the activation rows."""
    short = vector or sum(rows) // len(rows) < _MSD_SHORT_M
    m, n = (_MSD_SHORT_BASE_M, _MSD_SHORT_BASE_N) if short else (_LEGACY_TILE_M, _CUBE_TILE_N)
    if vector:
        n = min(n, _align(spec.n, _CUBE_FRACTAL_MN))
    return replace(spec, tile_m=spec.tile_m or group.base_m or m, tile_n=spec.tile_n or group.base_n or n)


def _expanded_int4_tiles(spec: MatrixKernelSpec, group: GroupedMatrixParams, live: int, *,
                         a4w4: bool, groups: int) -> MatrixKernelSpec:
    """Arch35 GroupedS{4,8}S4 tilers consume signed, expanded INT8 operands."""
    if a4w4:
        if groups > 1 and (spec.k // groups) % 2:
            raise ModelingError("grouped_s4s4_requires_even_group_k")
        base_m, base_n = _LEGACY_TILE_M, _CUBE_TILE_N
    else:
        if groups > 1 and spec.k // groups != _S8S4_GROUP_K:
            raise ModelingError("grouped_s8s4_requires_group_256")
        base_m, base_n = min(live, _HALF_TILE_M), min(spec.n, _CUBE_TILE_N)
    # V5 sign-extends W4 directly. The ABI bias is an offline unsigned
    # correction which SetMmTilingData explicitly keeps out of this MMAD.
    return replace(spec, has_bias=False, transpose_b=spec.transpose_b and spec.layout_b not in _NZ_LAYOUTS,
                   tile_m=spec.tile_m or group.base_m or _align(base_m, _CUBE_FRACTAL_MN),
                   tile_n=spec.tile_n or group.base_n or _align(base_n, _CUBE_FRACTAL_MN),
                   tile_k=spec.tile_k or _A5_INT4_TILE_K)


def _gmm_launch(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MatrixKernelSpec, group: GroupedMatrixParams,
) -> _GmmLaunch:
    if not hw.microarch.present:
        raise ValueError("grouped_moe_requires_microarchitecture")
    arch = hw.microarch.value
    abi = op.validate_executable_abi()
    if abi.implementation_id not in _SUPPORTED_ABIS:
        raise ValueError(f"grouped_moe_unregistered_implementation:{abi.implementation_id}")
    if abi.aclnn_symbol not in _SUPPORTED_ABIS[abi.implementation_id]:
        raise ValueError(f"grouped_moe_unsupported_abi_symbol:{abi.aclnn_symbol}")
    die = op.occurrence_key[2]
    situ = abi.implementation_id == GROUPED_SITU_IMPLEMENTATION
    fused = abi.implementation_id in GROUPED_SWIGLU_IMPLEMENTATIONS or situ
    dequant = spec.variant == KernelVariant.DEQUANT_SWIGLU_QUANT.value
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
    if gated and (spec.n % 2 or epilogue.epilogue_activation not in {ActivationOp.NONE.value, ActivationOp.SWIGLU.value, ActivationOp.SITU.value}):
        raise ValueError("grouped_moe_swiglu_requires_paired_columns")
    algebra = op.semantics.value if op.semantics.present else None
    situ_program = algebra if isinstance(algebra, VectorSemantics) and algebra.situ.present else None
    if situ and (hw.soc_arch != DeviceArch.A5.value or situ_program is None or epilogue.epilogue_activation != ActivationOp.SITU.value
                 or not (epilogue.act_mx_scaled and epilogue.weight_mx_scaled)):
        raise ModelingError("grouped_situ_requires_bound_mx_vector_terms")
    mx_matrix = hw.soc_arch == DeviceArch.A5.value and (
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
    capture = op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != PlanCaptureMode.EAGER.value, op.capture_mode, "device_kernel"))
    return _GmmLaunch(
        op=op, hw=hw, spec=spec, group=group, abi=abi, arch=arch, capture=capture, dequant=dequant,
        die=die, epilogue=epilogue, fused=fused, gated=gated, live=live, minimum_active=minimum_active,
        mx_matrix=mx_matrix, output_bytes=output_bytes, path=path, port=port, rows=rows, situ=situ,
        situ_program=situ_program, stream=stream, width=width,
    )


def _gmm_ports(launch: _GmmLaunch) -> _GmmPorts:
    op, path, epilogue = launch.op, launch.path, launch.epilogue
    group, spec = launch.group, launch.spec
    accumulator = launch.live * spec.n * (_bits(spec.dtype_a) // 8 if launch.dequant else _ACCUMULATOR_BYTES)
    inputs = op.input_ports
    activation_port = _operand_port(inputs, "activation", "x", "input", "x1", "payload", "expanded_x", "output")
    weight_port = _operand_port(inputs, "weight", "weights", "x2", "w")
    activation_scale = _operand_port(inputs, *_TOKEN_SCALE_PORT_NAMES)
    weight_scale = _operand_port(inputs, *GMM_WEIGHT_SCALE_PORTS)
    weight_offset = _operand_port(inputs, *_OFFSET_PORT_NAMES)
    bias_port = _operand_port(inputs, "bias", "biases")
    output_port = _operand_port(op.output_ports, "output", "y", "out", "y1")
    output_scale = _operand_port(op.output_ports, "output_scale", "out_scale", "scale_out", "scale", "activation_scales")
    if not output_port.present and len(op.output_ports) == 1:
        output_port = Slot.of(PortName(op.output_ports[0].port_name))
    active_groups = sum(row > 0 for row in launch.rows)
    scale_bank_bytes: Slot[int] = EMPTY_SLOT
    if active_groups and not weight_scale.present:
        weight = next((port for port in inputs if port.port_name == PhysicalPort.WEIGHT.value), None)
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
    if launch.mx_matrix:
        # Both E8M0 planes are Cube inputs. Mixed FP4→FP8 can stage
        # the weight scale through vector UB before the paired LoadData.
        if not weight_scale.present:
            weight_scale = Slot.of(PortName("scale_b"))
        if not activation_scale.present:
            activation_scale = Slot.of(PortName("scale_a"))
    descriptor_bytes, scalar_ops = _group_descriptor(group, launch.rows, active_groups, inputs, spec)
    return _GmmPorts(
        accumulator=accumulator, activation_port=activation_port, activation_scale=activation_scale,
        active_groups=active_groups, bias_port=bias_port, descriptor_bytes=descriptor_bytes,
        epilogue=epilogue, inputs=inputs, output_port=output_port, output_scale=output_scale,
        scalar_ops=scalar_ops, scale_bank_bytes=scale_bank_bytes, weight_offset=weight_offset,
        weight_port=weight_port, weight_scale=weight_scale,
    )


def _expert_plan(launch: _GmmLaunch, ports: _GmmPorts) -> _ExpertPlan:
    output_owners: tuple[int, ...] = ()
    accumulator, weight_scale = ports.accumulator, ports.weight_scale
    stream, op, fused = launch.stream, launch.op, launch.fused
    path, live, rows = launch.path, launch.live, launch.rows
    hw, arch, group = launch.hw, launch.arch, launch.group
    spec, abi = launch.spec, launch.abi
    epilogue, scale_bank_bytes = ports.epilogue, ports.scale_bank_bytes
    matrix_spec = replace(spec, has_bias=path.has_nonempty_bias) if path.has_nonempty_bias and not spec.has_bias else spec
    matrix_rows = rows
    int4_gmm = path.msd or path.unpack_bank or path.a4w4
    if path.msd:
        matrix_rows = tuple(2 * count for count in rows)
        matrix_spec = replace(matrix_spec, dtype_a=DTypeCode.INT4, compute_dtype=DTypeCode.INT4, activation_scale_format="")
        if not fused:
            matrix_spec = _msd_tiles(matrix_spec, group, rows, path.msd_vector)
    elif path.unpack_bank:
        matrix_spec = replace(matrix_spec, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8, compute_dtype=DTypeCode.INT8)
    elif path.a4w4:
        matrix_spec = replace(matrix_spec, compute_dtype=DTypeCode.INT4)
    elif path.mx_cast:
        matrix_spec = replace(matrix_spec, compute_dtype=DTypeCode.MXFP8)
    if int4_gmm and path.mixed_output:
        # The paired AIV consumes token scales only after the last K group.
        matrix_spec = replace(matrix_spec, activation_scale_format="")
        epilogue = replace(epilogue, activation_scale_group_size=0)
    precision = operator_choice(_dtype(matrix_spec.compute_dtype), _PRECISIONS)
    peak = hw.native_cube_peak_tflops(precision)
    aics = stream.aic_core_partition or tuple(range(arch.aic_count))
    antiquant = _Antiquant(epilogue.weight_scale_group_size, epilogue.weight_scale_dtype or spec.weight_scale_format)
    if _weight_dtype(spec.dtype_b) == DTypeCode.INT4:
        antiquant = _weight_antiquant(op, spec, epilogue)
    if int4_gmm and antiquant.group_size and spec.k % antiquant.group_size:
        raise ModelingError("grouped_int4_k_must_divide_into_whole_scale_groups")
    quant_groups = spec.k // antiquant.group_size if int4_gmm and antiquant.group_size else 1
    if path.msd_vector and spec.k // quant_groups != _MSD_VECTOR_K:
        raise ModelingError("grouped_msd_vector_dequant_requires_group_256")
    if path.msd and antiquant.offset_dtype and (spec.k // quant_groups) % _A8W4_K_UNIT:
        raise ModelingError("grouped_msd_offset_requires_group_k_aligned_64")
    if path.unpack_bank and not arch.has_ub_to_l1 and quant_groups > 1:
        # GroupedMatmulTiling::A8W4 fixes the fake-quant per-group
        # shape to 128 × 128 × 64. Per-channel uses the A8W8 tiler.
        matrix_spec = replace(matrix_spec, tile_n=spec.tile_n or group.base_n or _LEGACY_TILE_M,
                              tile_k=spec.tile_k or _A8W4_K_UNIT)
    fake_channel = path.unpack_bank and not arch.has_ub_to_l1 and quant_groups == 1 and path.mixed_output
    channel_bank_bytes = 0
    if fake_channel:
        channel_bank_bytes = scale_bank_bytes.value_or(spec.n * _row_bytes(1, _bits(antiquant.scale_dtype)))
        channel_dtype = DTypeCode.BF16 if spec.output_dtype == DTypeCode.BF16 else DTypeCode.FP32
        antiquant = replace(antiquant, scale_dtype=channel_dtype)
        scale_bank_bytes = EMPTY_SLOT
    if int4_gmm and not weight_scale.present:
        weight_scale = Slot.of(PortName("scale_b"))
    expanded_path: ExpandedInt4 = "none"
    if path.unpack_bank and arch.has_ub_to_l1:
        expanded_path = "s4s4" if path.a4w4 else "s8s4"
        if antiquant.offset_dtype and (path.a4w4 or quant_groups > 1 or spec.output_dtype != DTypeCode.FP16):
            raise ModelingError("grouped_int4_offset_requires_s8s4_fp16_per_channel")
        matrix_spec = _expanded_int4_tiles(matrix_spec, group, live, a4w4=path.a4w4, groups=quant_groups)
    elif antiquant.offset_dtype and (path.unpack_bank or path.a4w4):
        raise ModelingError("grouped_arch22_int4_offset_requires_msd_with_bias")
    offset_sum = bool(antiquant.offset_dtype and (path.msd or (path.unpack_bank and arch.has_ub_to_l1)))
    post = _PostInputs(path.msd_vector or fake_channel, offset_sum, path.msd and path.mixed_output)
    if path.mixed_output and int4_gmm and not fake_channel:
        accumulator = live * spec.n * _PARTIAL_BYTES * (2 if path.msd else 1)
    half = not launch.gated and precision in {DTypeCode.BF16, DTypeCode.FP16} and _dtype(spec.dtype_a) == _dtype(spec.dtype_b) == precision
    half_ping_pong = arch.has_ub_to_l1 and half
    # Standalone library replays declare cold weights with the bypass flag.
    # Graph-bound ports instead take residency from the shared ledger.
    warm_weights = (half_ping_pong and abi.binding_origin == BindingOrigin.CALLER.value
                    and not op.input_ports and not spec.l2_weight_cache_disable)
    matrix = _matrix_work(matrix_spec, group, matrix_rows, arch, precision, epilogue,
                          len(aics), has_l2=hw.l2_service_bytes_per_s > 0,
                          half_ping_pong=half_ping_pong, catlass=abi.implementation_id == NativeImplementation.CATLASS_GROUPED_GEMM_BF16.value,
                          warm_weights=warm_weights, antiquant=antiquant, post=post, scale_bank_bytes=scale_bank_bytes,
                          paired_gate=path.paired_gate, tensor_api=path.tensor_api,
                          fp8_block_k=path.fp8_block_k, a5_mix=arch.has_l0c_to_ub and (path.mixed_output or fused),
                          quant_groups=quant_groups, expanded=expanded_path,
                          mx_resplit=path.mx_resplit, peak_flops=peak * _OPS_PER_TFLOP)
    if path.msd:
        matrix = replace(matrix, useful=matrix.useful // 2)
    cube_owners = aics[:matrix.active_owners]
    if path.mixed_output or fused:
        output_owners = matrix_paired_aivs(
            stream, arch, cube_owners,
            both=arch.has_l0c_to_ub or (path.msd and not path.msd_cv11) or path.a4w4 or fused
            or (path.unpack_bank and quant_groups > 1),
        )
    return _ExpertPlan(
        accumulator=accumulator, aics=aics, antiquant=antiquant, channel_bank_bytes=channel_bank_bytes,
        cube_owners=cube_owners, epilogue=epilogue, expanded_path=expanded_path,
        fake_channel=fake_channel, half_ping_pong=half_ping_pong, int4_gmm=int4_gmm, matrix=matrix,
        matrix_spec=matrix_spec, offset_sum=offset_sum, output_owners=output_owners, peak=peak, post=post,
        precision=precision, quant_groups=quant_groups, weight_scale=weight_scale,
    )


def _gated_output(
    launch: _GmmLaunch, ports: _GmmPorts, plan: _ExpertPlan | None, graph: _GmmGraph, usage: _GmmUsage,
) -> tuple[_GmmUsage, tuple[int, ...]]:
    matrix = plan.matrix if plan else None
    output_owners = plan.output_owners if plan else ()
    accumulator = plan.accumulator if plan else ports.accumulator
    weight_scale = plan.weight_scale if plan else ports.weight_scale
    epilogue = plan.epilogue if plan else ports.epilogue
    ub, dequant_workspace, epilogue_us = usage.ub, usage.dequant_workspace, usage.epilogue_us
    width, stream, path = launch.width, launch.stream, launch.path
    live, situ_program, rows = launch.live, launch.situ_program, launch.rows
    hw, arch, dequant = launch.hw, launch.arch, launch.dequant
    die, spec, port = launch.die, launch.spec, launch.port
    bias_port, active_groups, inputs = ports.bias_port, ports.active_groups, ports.inputs
    activation_scale = ports.activation_scale
    if situ_program is not None and launch.situ and live and matrix is not None:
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
            graph.append(stage)
        graph.vector_ops.extend(vector_work.aiv_ops_by_dtype)
        ub = max(ub, vector_program_ub_peak(situ_program, len(aiv_owners), arch.ub_bytes))
    elif launch.gated and live:
        items = live * width
        vectors = stream.aiv_core_partition or tuple(range(arch.aiv_count))
        if dequant:
            count, packed_bytes = _dequant_owners(spec, arch, live, len(rows), len(vectors))
            output_owners = vectors[:count]
            ub = max(ub, packed_bytes)
        elif not arch.has_l0c_to_ub:
            # A3's global workspace breaks the Cube→Vector pairing.
            output_owners = vectors[:min(live, len(vectors))]
        epilogue_ops = _epilogue_ops(live, width, mx_output=port.scale_plane == ScaleFormat.E8M0_BLOCK1X32.value,
                                     scaled_inputs=dequant or _dtype(spec.compute_dtype) == DTypeCode.INT8,
                                     smooth_scale=epilogue.has_smooth_scale, dequant_cast=dequant)
        read = []
        if dequant or not arch.has_l0c_to_ub:
            read.append(_read(die, arch, accumulator, vector=True, operand_port=ports.activation_port if dequant else EMPTY_SLOT))
        if path.msd:
            assist = next((p for p in inputs if p.port_name in {OperandName.WEIGHT_ASSIST_MATRIX.value, OperandName.WEIGHT_ASSIST.value}), None)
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
            graph.append(LeafStageSpec("load_epilogue", hbm_accesses=tuple(read),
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
        if path.paired_gate and not path.tensor_api and not launch.mx_matrix and port.scale_plane == ScaleFormat.PER_TOKEN_FP32.value:
            scratch = items * _FP32_BYTES
        if dequant and arch.has_l0c_to_ub and width > _DEQUANT_FULL_WIDTH:
            scratch = items * _FP32_BYTES
        tail_ops = _SWIGLU_ROW_QUANT_OPS * items if scratch else 0
        vector_work = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", epilogue_ops - tail_ops),))
        graph.vector_ops.extend(vector_work.aiv_ops_by_dtype)
        epilogue_us = vector_work.vector_time_us(dict(hw.vector_peaks_tflops))
        graph.append(LeafStageSpec("swiglu_quant", vector_work, latency_ms=sfu_ms, latency_from_first_service=True,
                             placement=(PipePlacement("aiv", output_owners),)))
        if scratch:
            dequant_workspace = max(dequant_workspace, scratch)
            graph.append(LeafStageSpec("store_swiglu", hbm_accesses=(_write(die, arch, scratch, vector=True),),
                                 placement=(PipePlacement("mte3", output_owners),)))
            if not dequant:
                graph.append(_sync_all(hw, "row_reduce_ready"))
            graph.append(LeafStageSpec("reload_swiglu", hbm_accesses=(_read(die, arch, scratch, vector=True),),
                                 placement=(PipePlacement("mte2_aiv", output_owners),)))
            reduction = ResourceWorkTerms(aiv_ops_by_dtype=(("fp32", tail_ops),))
            graph.vector_ops.extend(reduction.aiv_ops_by_dtype)
            epilogue_us += reduction.vector_time_us(dict(hw.vector_peaks_tflops))
            graph.append(LeafStageSpec("row_quant", reduction, placement=(PipePlacement("aiv", output_owners),)))
        ub = max(ub, min(width, _EPILOGUE_VECTOR_LANES) * _EPILOGUE_FRAGMENT_BYTES_PER_LANE)
    return replace(usage, dequant_workspace=dequant_workspace, ub=ub, epilogue_us=epilogue_us), output_owners


def _store_result(
    launch: _GmmLaunch, ports: _GmmPorts, plan: _ExpertPlan | None, graph: _GmmGraph,
    usage: _GmmUsage, output_owners: tuple[int, ...],
) -> _GmmUsage:
    matrix = plan.matrix if plan else None
    cube_owners = plan.cube_owners if plan else ()
    fixpipe = usage.fixpipe
    gated, path, live = launch.gated, launch.path, launch.live
    output_bytes, hw, arch = launch.output_bytes, launch.hw, launch.arch
    die, spec, port = launch.die, launch.spec, launch.port
    output_port, output_scale = ports.output_port, ports.output_scale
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
        graph.append(store)
    return replace(usage, fixpipe=fixpipe)


def _finish_grouped(
    launch: _GmmLaunch, plan: _ExpertPlan | None, graph: _GmmGraph, usage: _GmmUsage, schedule_start: int,
) -> LeafExecutionProgram:
    stages, edges = graph.stages, graph.edges
    stages_access, vector_ops = graph.stages_access, graph.vector_ops
    matrix = plan.matrix if plan else None
    issued: tuple[tuple[ComputePrecision, float], ...] = ((plan.precision, plan.matrix.issued),) if plan else ()
    useful: tuple[tuple[ComputePrecision, float], ...] = ((plan.precision, plan.matrix.useful),) if plan else ()
    mte1 = plan.matrix.mte1_bytes if plan else 0
    cube_us = plan.matrix.useful / (plan.peak * 1e6) if plan else 0.0
    minimum_active, gated, op = launch.minimum_active, launch.gated, launch.op
    path, live, output_bytes = launch.path, launch.live, launch.output_bytes
    hw, arch, dequant = launch.hw, launch.arch, launch.dequant
    spec, abi = launch.spec, launch.abi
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
    hbm_read = sum(access.miss_bytes for access in stages_access if access.direction == AccessDirection.READ.value)
    hbm_write = sum(access.miss_bytes for access in stages_access if access.direction == AccessDirection.WRITE.value)
    hits = sum(access.hit_bytes for access in stages_access)
    input_bytes = live * _row_bytes(spec.n if dequant else spec.k, _bits(_dtype(spec.dtype_a)))
    weight_bytes = (min(minimum_active * matrix.compulsory_weight_per_expert,
                        matrix.weight_bytes - matrix.weight_hits) if matrix else 0)
    if path.unpack_bank and plan and matrix:
        expanded_path, antiquant = plan.expanded_path, plan.antiquant
        fake_channel, channel_bank_bytes = plan.fake_channel, plan.channel_bank_bytes
        # Expanded INT8 workspace is algorithmic traffic. The compulsory
        # input for the lower bound is the original packed INT4 bank.
        packed_bank, expanded_bank = _bank_bytes(spec, expanded_path)
        raw_scale_delta = channel_bank_bytes - spec.n * _row_bytes(1, _bits(antiquant.scale_dtype)) if fake_channel else 0
        weight_bytes = min(weight_bytes, minimum_active * (matrix.compulsory_weight_per_expert
                                                         - expanded_bank + packed_bank + raw_scale_delta))
    read_us = min(hbm_read, input_bytes + weight_bytes) / (max(arch.hbm_read_gbps, hw.hbm_peak_gbps) * 1_000)
    write_us = output_bytes / (max(arch.hbm_write_gbps, hw.hbm_peak_gbps) * 1_000)
    hbm_us = max(read_us, write_us)
    compute_us = max(cube_us, usage.epilogue_us)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
        "MIX" if launch.fused or path.mixed_output or path.unpack_bank or path.msd or (matrix and matrix.dequant_ops) else "AIV" if dequant else "AIC", launch.capture,
        TheoreticalLowerBound(compute_us, hbm_us, 0.0, l_star_us=max(compute_us, hbm_us)),
        primitive_manifest_sha256=hw.primitive_binding.manifest_sha256, upstream_source_ref=abi.upstream_source_ref,
    )
    work = ResourceWorkTerms(
        aic_flops=issued, aiv_ops=sum(stage.work.aiv_ops for stage in stages),
        aiv_ops_by_dtype=tuple(vector_ops), mte1_bytes=mte1,
        mte2_aic_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == TransferPipe.MTE2_AIC.value),
        mte2_aiv_bytes=sum(a.aligned_bytes for a in stages_access if a.copy_pipe == TransferPipe.MTE2_AIV.value),
        mte3_bytes=(sum(stage.work.mte3_bytes for stage in stages)
                    + sum(a.aligned_bytes for a in stages_access if a.copy_pipe == TransferPipe.MTE3.value)),
        fixpipe_bytes=usage.fixpipe, hbm_read_bytes=hbm_read,
        hbm_write_bytes=hbm_write, l2_bytes=hits,
        extended=tuple(term for stage in stages for term in stage.work.extended),
    )
    floor_role = "vector" if dequant else "mix" if gated or path.mixed_output else "cube"
    minimum = next((value for role, value in arch.invocation_floors_ms if role == floor_role), 0.0) if (
        stages and (launch.mx_matrix or dequant or path.mixed_output or launch.fused)
    ) else 0.0
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", work, lineage, launch.stream,
        emitted_ports=(launch.port,), stages=tuple(stages), sync_edges=tuple(edges), useful_flops=Metric.present(useful),
        floor=LowerBoundFloor(minimum_ms=minimum, provenance="hardware_invocation" if minimum else "none"),
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=max(op.workspace_bytes, usage.dequant_workspace),
            l1_peak_bytes=matrix.l1 if matrix else 0, l0a_peak_bytes=matrix.l0a if matrix else 0,
            l0b_peak_bytes=matrix.l0b if matrix else 0, l0c_peak_bytes=matrix.l0c if matrix else 0,
            ub_peak_bytes=usage.ub, l2_hit_bytes=hits, l2_miss_bytes=hbm_read + hbm_write,
            hbm_read_bytes=hbm_read, hbm_write_bytes=hbm_write,
        ),
    )


def _program(op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MatrixKernelSpec,
             group: GroupedMatrixParams) -> LeafExecutionProgram:
    """Bind the group list, panel schedule and output publication."""
    launch = _gmm_launch(op, hw, spec, group)
    ports = _gmm_ports(launch)
    graph = _GmmGraph(launch.arch)
    usage = _GmmUsage.before_output(launch.path.workspace)
    arch, die = launch.arch, launch.die
    inputs = ports.inputs
    if ports.descriptor_bytes:
        graph.append(LeafStageSpec("groups", hbm_accesses=(_read(
            die, arch, ports.descriptor_bytes, vector=launch.dequant,
            operand_port=_operand_port(inputs, "group_list", "groupList", "group_index"),
        ),)))
    if ports.scalar_ops:
        graph.append(LeafStageSpec("group_tiling", latency_ms=ports.scalar_ops * 1_000 / arch.clock_hz))
    schedule_start = len(graph.stages)
    plan = None
    if launch.live and not launch.dequant:
        plan = _expert_plan(launch, ports)
        usage = _prepare_experts(launch, ports, plan, graph)
        load, post_params = _expert_load(launch, ports, plan)
        load, interval = _expert_service_rates(launch, plan, graph, load)
        usage, pipelined = _emit_matrix_pipeline(launch, plan, graph, usage, load, interval)
        if (launch.fused or launch.path.mixed_output) and not pipelined:
            usage = _publish_partials(launch, ports, plan, graph, usage, post_params)
    usage, output_owners = _gated_output(launch, ports, plan, graph, usage)
    usage = _store_result(launch, ports, plan, graph, usage, output_owners)
    return _finish_grouped(launch, plan, graph, usage, schedule_start)


_GROUPED_M_BLOCK: Final = 16
_GROUPED_N_BLOCK: Final = 32
_GROUPED_K_BLOCK: Final = 16
_GROUPED_BASE_K_ALIGNMENT: Final = 32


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
