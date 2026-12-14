# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MC2 per-row layouts, quantization and directional port accesses."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir import PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import LayerQuantBinding
from mindie_agent.sim.ir.leaf_linkage import StorageFormat, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    PipePlacement,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.logical_graph import routed_activation_dtype
from mindie_agent.sim.ir.op_extended_contracts import Mc2RoutingDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    AIV_PLACEMENT_PIPES,
    MC2_FRAME_ALIGNMENT_BYTES,
    MC2_FRAME_PAYLOAD_BYTES,
    MC2_FRAME_WIRE_BYTES,
)
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

FRAME_PAYLOAD_BYTES: Final[int] = MC2_FRAME_PAYLOAD_BYTES
FRAME_WIRE_BYTES: Final[int] = MC2_FRAME_WIRE_BYTES
UB_ALIGN_BYTES: Final[int] = MC2_FRAME_ALIGNMENT_BYTES
FRAME_FLAG_BYTES: Final[int] = FRAME_WIRE_BYTES - FRAME_PAYLOAD_BYTES
EXPERT_STATUS_RECORD_BYTES: Final[int] = UB_ALIGN_BYTES
MX_GROUP_SIZE: Final[int] = 32
MX_ALIGN_BYTES: Final[int] = 256
GROUP_QUANT_SIZE: Final[int] = 128
FP32_SCALE_BYTES: Final[int] = 4
INT32_BYTES: Final[int] = 4
INT64_BYTES: Final[int] = 8
TRIPLE_META_BYTES: Final[int] = 12
INT8_QUANT_OPS: Final[int] = 7
FP8_QUANT_OPS: Final[int] = 5
_BF16_REGISTER_LANES: Final[int] = 128
MX32_TILE_ELEMS: Final[int] = 2 * _BF16_REGISTER_LANES
_EXPONENT_REDUCE_GROUP_LANES: Final[int] = 16
_EXPONENT_REDUCE_OPS_PER_TILE: Final[int] = (
    _BF16_REGISTER_LANES - _BF16_REGISTER_LANES // _EXPONENT_REDUCE_GROUP_LANES
)
_SCALE_REGISTER_CONSTANTS: Final[int] = 7
_SCALE_OPS_PER_GROUP: Final[int] = 13
_RESCALE_CAST_OPS_PER_ELEMENT: Final[int] = 5

COMM_QUANT_MODE_PASSTHROUGH: Final[int] = 0
COMM_QUANT_MODE_INT8: Final[int] = 2
COMM_QUANT_MODE_MX_E5M2: Final[int] = 3
COMM_QUANT_MODE_MX: Final[int] = 4
_MX_COMBINE_MODES: Final[frozenset[int]] = frozenset({COMM_QUANT_MODE_MX, COMM_QUANT_MODE_MX_E5M2})
_INT8_SCALE_GRAIN: Final[int] = UB_ALIGN_BYTES // FP32_SCALE_BYTES
_INT8_FUSED_ELEMENTS: Final[int] = 512 // FP32_SCALE_BYTES
_MX_FLAG_BYTES: Final[int] = FRAME_FLAG_BYTES // 2
COMM_QUANT_OPS_PER_ELEMENT: Final[int] = 3

EXPERTS_PER_COUNT_CORE_TARGET: Final[int] = 16
MAX_COUNT_CORES: Final[int] = 8
ALL_TO_ALL_MAX_CORE_NUM: Final[int] = 40
PERGROUP_SMOOTH_MAX_CORE_NUM: Final[int] = 48
GROUP_SEND_RANK_NUM: Final[int] = 4
GROUP_SEND_MIN_GROUPS: Final[int] = 2
COMBINE_MAX_RECV_AIV: Final[int] = 32
SERIAL_MODE_MAX_BS_PER_RANK: Final[int] = 32
SERIAL_MODE_MAX_EP_WORLD_SIZE: Final[int] = 16
_LOW_BATCH_SEND_FACTOR: Final[int] = 2
_COUNT_SYNC_RECORD_ELEMS: Final[int] = UB_ALIGN_BYTES // INT32_BYTES
_STATUS_POLL_VECTOR_OPS_PER_EXPERT: Final[int] = 3
_COMBINE_FLAG_MASK_LANES: Final[int] = 64
_COMBINE_FLAG_ELEMS_PER_BLOCK: Final[int] = FRAME_FLAG_BYTES // INT32_BYTES
_HIERARCHY_HOP_LEVELS: Final[int] = 2

FLOAT_ROWS: Final[frozenset[str]] = frozenset({"bf16", "fp16"})
FP8_ROWS: Final[frozenset[str]] = frozenset({"fp8_e4m3", "fp8_e5m2"})
FP4_ROWS: Final[frozenset[str]] = frozenset({"fp4_e2m1", "fp4"})
_DISPATCH_QUANT_MAP: Final[Mapping[str, int]] = MappingProxyType({
    "none": COMM_QUANT_MODE_PASSTHROUGH, "per_token_int8": COMM_QUANT_MODE_INT8, "mx": COMM_QUANT_MODE_MX,
})

_PhaseDetail = bool | int | float | str | None | tuple["_PhaseDetail", ...] | Mapping[str, "_PhaseDetail"]
MX_SOURCE: Mapping[str, _PhaseDetail] = MappingProxyType({
    "repository": "cann/ops-transformer", "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "path": "mc2/common/op_kernel/quantize_functions.h",
    "sha256": "cecceda01dc86aeeb28728316c41749fcaa5c7a9b3a56826fdea2ab8dd0acc78",
    "symbols": ("ComputeMaxExp", "ComputeScale", "ComputeFp8Data"),
    "lines": ((80, 154), (198, 269), (362, 455)),
})
SOURCE = MappingProxyType({
    "repository": "cann/ops-transformer", "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "branch": "arch35_mte_fullmesh; shared_expert_ranks=0; no_elastic_mask",
    "dispatch_sha256": "76db25293e4d3b34784012ace8fd824a977e4055fa974a9e3370c99975467c1e",
    "combine_sha256": "133aef717fce163e06f942c82ffb162e5cc0fe8d8e9c56fcbaaccd13afd63429",
    "quant_header_sha256": "46fec97abaec206c9b41bd1b3ab690d7c0ff7fe7a09961599b8c56f304543ed5",
    "binary_match": "not_established_by_source_reference",
})


@dataclass(frozen=True, slots=True)
class RowLayout:
    """Framed MC2 token row layout (480B data + 32B flag = 512B blocks)."""

    width: int
    input_dtype: str
    payload_dtype: str
    quant_mode: str
    input_bytes: int
    payload_bytes: int
    input_scale_bytes: int
    scale_bytes: int
    expert_scale_bytes: int
    scale_offset_bytes: int
    triple_offset_bytes: int
    blocks: int
    packet_bytes: int
    materialized_bytes: int

    @property
    def data_region_bytes(self) -> int:
        return self.blocks * FRAME_PAYLOAD_BYTES

    @property
    def flag_bytes(self) -> int:
        return self.blocks * FRAME_FLAG_BYTES


def _align_multiple(value: int | float, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def dispatch_layout(
    width: int, *, input_dtype: str = "bf16", payload_dtype: str = "bf16",
    quant_mode: str = "none", input_scale_bytes: int = 0, has_expert_scales: bool = False,
) -> RowLayout:
    """Full token layout from QuantInit + FillTriple + 480/512 packaging."""
    if not isinstance(width, int) or width < 1:
        raise ModelingError("mc2_width_requires_positive_integer")
    if input_dtype not in FLOAT_ROWS | FP8_ROWS | {"int8"}:
        raise ModelingError("mc2_input_dtype_unsupported")
    if payload_dtype not in FLOAT_ROWS | FP8_ROWS | FP4_ROWS | {"int8"}:
        raise ModelingError("mc2_payload_dtype_unsupported")
    if not isinstance(input_scale_bytes, int) or input_scale_bytes < 0:
        raise ModelingError("mc2_input_scales_require_nonnegative_byte_count")
    incoming, outgoing = math.ceil(width * dtype_bytes(input_dtype)), math.ceil(width * dtype_bytes(payload_dtype))
    if quant_mode == "none":
        if input_dtype != payload_dtype:
            raise ModelingError("mc2_unquantized_requires_identical_representation")
        scale, offset = input_scale_bytes, _align_multiple(outgoing, UB_ALIGN_BYTES)
    else:
        if input_dtype not in FLOAT_ROWS or input_scale_bytes:
            raise ModelingError("mc2_quantized_input_requires_unscaled_float_row")
        if quant_mode == "per_token" and payload_dtype in FP8_ROWS | {"int8"}:
            scale, offset = FP32_SCALE_BYTES, _align_multiple(outgoing, UB_ALIGN_BYTES)
        elif quant_mode == "mx" and payload_dtype in FP8_ROWS | FP4_ROWS:
            scale, offset = _align_multiple(math.ceil(width / MX_GROUP_SIZE), 2), _align_multiple(outgoing, MX_ALIGN_BYTES)
        elif quant_mode == "per_group" and payload_dtype in FP8_ROWS:
            scale, offset = math.ceil(width / GROUP_QUANT_SIZE) * FP32_SCALE_BYTES, _align_multiple(outgoing, GROUP_QUANT_SIZE)
        else:
            raise ModelingError("mc2_quantization_branch_unsupported")
    triple = _align_multiple(offset + scale, UB_ALIGN_BYTES)
    blocks = math.ceil((triple + FRAME_FLAG_BYTES) / FRAME_PAYLOAD_BYTES)
    expert_scale = FP32_SCALE_BYTES if has_expert_scales else 0
    return RowLayout(
        width, input_dtype, payload_dtype, quant_mode, incoming, outgoing, input_scale_bytes,
        scale, expert_scale, offset, triple, blocks, blocks * FRAME_WIRE_BYTES,
        outgoing + scale + TRIPLE_META_BYTES + expert_scale,
    )


def combine_layout(
    width: int, *, dtype: str = "bf16", comm_quant_mode: int = 0, mx_in_flag: bool = False,
) -> RowLayout:
    """A5Mte::Init + QuantInit in moe_distribute_combine_v2/op_kernel.

    Small-batch MX stores fifteen E8M0 factors per 480-byte block alongside
    its 16-byte flag. Neither the input nor the final materialization is FP8.
    """
    if dtype not in FLOAT_ROWS or type(width) is not int or width < 1:
        raise ModelingError("mc2_combine_requires_positive_float_row")
    if mx_in_flag and comm_quant_mode not in _MX_COMBINE_MODES:
        raise ModelingError("mc2_combine_flag_packing_requires_mx")
    row = width * 2
    if comm_quant_mode == COMM_QUANT_MODE_PASSTHROUGH:
        out, mode, payload, offset, scale = dtype, "none", row, 0, 0
        wire = row
    elif comm_quant_mode == COMM_QUANT_MODE_INT8:
        # A5 covers the FP32 tail with complete 512-byte vector repeats.
        out, mode, payload = "int8", "per_group", width
        offset = align_up(width, UB_ALIGN_BYTES)
        scale = align_up(width, _INT8_FUSED_ELEMENTS) // _INT8_SCALE_GRAIN * 2
        wire = offset + scale
    elif comm_quant_mode in _MX_COMBINE_MODES:
        out = "fp8_e4m3" if comm_quant_mode == COMM_QUANT_MODE_MX else "fp8_e5m2"
        mode, payload = "mx", width
        offset = FRAME_PAYLOAD_BYTES if mx_in_flag else align_up(width, MX_ALIGN_BYTES)
        scale = align_up(ceil(width / MX_GROUP_SIZE), 2)
        wire = width if mx_in_flag else offset + scale
    else:
        raise ModelingError(f"mc2_combine_quantization_mode_unsupported:{comm_quant_mode}")
    blocks = ceil(wire / FRAME_PAYLOAD_BYTES)
    return RowLayout(width, dtype, out, mode, row, payload, 0, scale, 0, offset, 0,
                     blocks, blocks * FRAME_WIRE_BYTES, row)


def mx32_work(width: int, input_dtype: str = "bf16", payload_dtype: str = "fp8_e4m3") -> dict[str, int]:
    """Non-Clip BF16->E4M3/FP4, full 256-value iterations with group-32 E8M0."""
    if input_dtype != "bf16" or payload_dtype not in {"fp8_e4m3", "fp4_e2m1", "fp4"} or width < MX32_TILE_ELEMS or width % MX32_TILE_ELEMS:
        raise ModelingError("mc2_mx32_requires_bf16_e4m3_or_fp4_and_width_multiple_256")
    iterations, scales = width // MX32_TILE_ELEMS, width // MX_GROUP_SIZE
    return {
        "max_exponent": _BF16_REGISTER_LANES + iterations * (MX32_TILE_ELEMS + _BF16_REGISTER_LANES + _EXPONENT_REDUCE_OPS_PER_TILE),
        "scale_construction": _SCALE_REGISTER_CONSTANTS * _BF16_REGISTER_LANES + _SCALE_OPS_PER_GROUP * scales,
        "rescale_cast": _RESCALE_CAST_OPS_PER_ELEMENT * width,
    }


def native_mc2_quant_mode(phase: Slot[Mc2RoutingDeclaration]) -> Slot[int]:
    if not phase.present:
        return EMPTY_SLOT
    route = phase.value
    if route.kind == Slot.of("combine"):
        return Slot.of(route.comm_quant_mode.value_or(COMM_QUANT_MODE_PASSTHROUGH))
    if route.dispatch_quant.present:
        return Slot.of(_DISPATCH_QUANT_MAP[route.dispatch_quant.value])
    return EMPTY_SLOT


def row_format(dtype: str) -> str:
    match canonical_format(dtype.strip().lower().replace("-", "_")):
        case "w8a8":
            return "int8"
        case "fp8":
            return "fp8_e4m3"
        case "fp4" | "float4_e2m1fn_x2":
            return "fp4_e2m1"
        case "mx_fp4" | "mxfp4_e2m1":
            return "mxfp4"
        case "mx_fp8" | "mxfp8_e4m3":
            return "mxfp8"
        case normalized:
            return normalized


def mega_layout(quant: LayerQuantBinding, name: str) -> StorageFormat:
    """The caller loads independent (N,K) matrices for both MegaMoe projections.

    vLLM-Ascend w8a8_mxfp8.py:556 keeps ND. w4a4_mxfp4.py:350
    packs the first weight as native NZ. All A8W4 projections,
    including A4W4's second projection, use packed C0=32 for the
    arch35 prologue (mega_moe_tiling_check.h::EXPERT_GMM_MODE_RULES).
    """
    role = name.removeprefix("shared_")
    if role not in {"weight1", "weight2"}:
        return "ND"
    shared = role != name
    weight = row_format(quant.ffn_shared_weight if shared else quant.ffn_routed_weight)
    if weight in {"mxfp4", "fp4_e2m1"}:
        activation = quant.activation_dtype if shared else routed_activation_dtype(quant)
        if role == "weight1" and row_format(activation) in {"mxfp4", "fp4_e2m1"}:
            return "FRACTAL_NZ"
        return "FRACTAL_NZ_C0_32"
    if weight in {"int8", "int4"}:
        return "FRACTAL_NZ"
    return "ND"


def precision(dtype: str) -> ComputePrecision:
    match row_format(dtype):
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4"
              | "fp8_e4m3" | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1") as prec:
            return prec
    raise ModelingError(f"mc2_compute_dtype_unsupported:{dtype}")


def row_bytes(width: int, dtype: str) -> int:
    fmt = row_format(dtype)
    if fmt in {"mxfp4", "mxfp8"}:
        return (ceil(width / 2) if fmt == "mxfp4" else width) + align_up(ceil(width / MX_GROUP_SIZE), 2)
    return ceil(width * dtype_bytes(fmt))


def ports_bytes(
    ports: tuple[TensorPortContract, ...], layouts: tuple[PhysicalTensorLayout, ...], *, payload_only: bool = False,
) -> int:
    if ports:
        return sum(
            min(port.payload_bytes, port.physical_bytes) if payload_only else port.physical_bytes
            for port in ports if not port.onchip_ub_resident
        )
    return sum(layout.physical_bytes for layout in layouts)


def port_accesses(
    op: PhysicalKernelOp, ports: tuple[TensorPortContract, ...], amount: int, sector: int,
    direction: Literal["read", "write"], *, payload_only: bool = False,
) -> tuple[DirectionalHbmAccess, ...]:
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == "read" else "mte3"
    accesses: list[DirectionalHbmAccess] = []
    remaining = amount
    for port in ports:
        if remaining <= 0:
            break
        cap = min(port.payload_bytes, port.physical_bytes) if payload_only else port.physical_bytes
        if port.onchip_ub_resident or cap <= 0:
            continue
        size = min(remaining, cap)
        remaining -= size
        accesses.append(DirectionalHbmAccess(
            op.occurrence_key[2], direction, size, size, 0, size, sector, size, pipe,
            operand_port=Slot.of(PortName(port.port_name)),
        ))
    if remaining > 0:
        accesses.append(DirectionalHbmAccess(op.occurrence_key[2], direction, remaining, remaining, 0, remaining, sector, remaining, pipe))
    return tuple(accesses)


def aiv_triple_placement(owners: tuple[int, ...]) -> tuple[PipePlacement, ...]:
    """Emit explicit PipePlacement across all three AIV/MTE pipes without double-scaling."""
    return tuple(PipePlacement(pipe, owners) for pipe in AIV_PLACEMENT_PIPES) if owners else ()


def _flag_accesses(die: int, flag_bytes: int, sector: int) -> tuple[tuple[DirectionalHbmAccess, ...], tuple[DirectionalHbmAccess, ...]]:
    if flag_bytes <= 0:
        return (), ()
    return (
        (DirectionalHbmAccess(die, "read", flag_bytes, flag_bytes, 0, flag_bytes, sector, flag_bytes, "mte2_aiv"),),
        (DirectionalHbmAccess(die, "write", flag_bytes, flag_bytes, 0, flag_bytes, sector, flag_bytes, "mte3"),),
    )


def _max_batch_per_rank(spec: MoeDispatchKernelSpec) -> int:
    ep = len(spec.native_peer_bytes) or (spec.routing.value.ep_world_size if spec.routing.present else 1)
    return spec.mc2_global_bs.value_or(0) // ep or ceil(spec.tokens)


def wire_row_geometry(
    spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, mode: int, *,
    combine: bool, framed: bool, aiv_count: int | None = None,
) -> tuple[int, int]:
    """Return ``(wire_bytes_per_row, blocks_per_token)`` for 480B+32B=512B framing."""
    row_dtype = row_format(spec.combine_dtype if combine else spec.dispatch_dtype)
    input_dtype = row_format(spec.dtype)
    if framed and combine and hw.soc_arch == "A5":
        max_bs = _max_batch_per_rank(spec)
        layout = combine_layout(
            spec.hidden_size, dtype=row_dtype if row_dtype in FLOAT_ROWS else input_dtype, comm_quant_mode=mode,
            mx_in_flag=mode in _MX_COMBINE_MODES and aiv_count is not None and max_bs < aiv_count,
        )
        return layout.packet_bytes, layout.blocks
    if framed and (mode == COMM_QUANT_MODE_PASSTHROUGH or (combine and mode == COMM_QUANT_MODE_INT8)):
        if combine:
            layout = combine_layout(spec.hidden_size, dtype=row_dtype)
        else:
            scale_bytes = ceil(spec.activation_scale_bytes / spec.tokens) if spec.tokens else 0
            layout = dispatch_layout(spec.hidden_size, input_dtype=input_dtype, payload_dtype=row_dtype, quant_mode="none", input_scale_bytes=scale_bytes)
        if hw.soc_arch == "A5":
            return layout.packet_bytes, layout.blocks
        return layout.payload_bytes + layout.scale_bytes + (0 if combine else TRIPLE_META_BYTES), layout.blocks
    if framed and not combine and mode == COMM_QUANT_MODE_INT8:
        if row_dtype not in FLOAT_ROWS | {"int8"}:
            raise ValueError("mc2_int8_dispatch_requires_int8_payload")
        layout = dispatch_layout(spec.hidden_size, input_dtype=input_dtype, payload_dtype="int8", quant_mode="per_token")
        return (layout.packet_bytes if hw.soc_arch == "A5" else layout.materialized_bytes), layout.blocks
    if mode == COMM_QUANT_MODE_MX:
        if hw.soc_arch != "A5":
            raise ValueError("mc2_mx_communication_requires_a5")
        row_dtype = "mxfp4" if not combine and row_dtype in {"mxfp4", "fp4_e2m1"} else "mxfp8"
        if framed and not combine:
            layout = dispatch_layout(spec.hidden_size, input_dtype=input_dtype, payload_dtype="fp4_e2m1" if row_dtype == "mxfp4" else "fp8_e4m3", quant_mode="mx")
            return layout.packet_bytes, layout.blocks
    elif mode == COMM_QUANT_MODE_INT8 and not combine and row_dtype in FLOAT_ROWS:
        row_dtype = "int8"
    payload = row_bytes(spec.hidden_size, row_dtype)
    scale = FP32_SCALE_BYTES if mode == COMM_QUANT_MODE_INT8 and not combine else 0
    if not combine and mode != COMM_QUANT_MODE_MX and spec.activation_scale_bytes and spec.tokens:
        scale = max(scale, ceil(spec.activation_scale_bytes / spec.tokens))
    wire = payload + scale
    if framed:
        if hw.soc_arch == "A5":
            blocks = max(1, ceil((align_up(wire, UB_ALIGN_BYTES) + (0 if combine else UB_ALIGN_BYTES)) / FRAME_PAYLOAD_BYTES))
            return blocks * FRAME_WIRE_BYTES, blocks
        wire = wire + (0 if combine else TRIPLE_META_BYTES)
    return wire, max(1, ceil(wire / FRAME_PAYLOAD_BYTES))
