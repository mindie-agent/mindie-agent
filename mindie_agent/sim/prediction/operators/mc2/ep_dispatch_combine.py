# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""EP MC2 DispatchV2/V3 and CombineV2/V3 framing, status sync, and fabric exchange.

[Role] Model A5 480B+32B=512B split-block framing, symmetric STATUS_SPACE count
  and CumSum soft-sync, active AIV core partitioning on (aiv, mte2_aiv, mte3),
  and directional fabric exchange routed through ``fabric_physics.py``.
[Invariants] Strictly directional tx/rx FabricPortKeys; zero declared_work reads;
  zero double-scaling of PipeCapTerm against placed AIV cores.
[Timeouts & Locks] Pure in-memory calculations; no locks or I/O.
[Side-Effect Policy] Returns immutable stage lists, sync edges, and layouts.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.sim.ir import FabricPortKey, PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.op_extended_contracts import Mc2RoutingDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    AIV_PLACEMENT_PIPES,
    MC2_FRAME_ALIGNMENT_BYTES,
    MC2_FRAME_PAYLOAD_BYTES,
    MC2_FRAME_WIRE_BYTES,
    CollectiveKind,
    DirectedPeerFlow,
    FabricRouteBinding,
    WireExchangeEmission,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Final[str] = "ascend"

_OPS_TRANSFORMER_REPO: Final[str] = "cann/ops-transformer"
_OPS_TRANSFORMER_REV: Final[str] = "db1f92d4c8e678068b6ab546a7179606caafcabf"
DISPATCH_V2_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_dispatch_v2/op_kernel/arch35/moe_distribute_dispatch_v2_a5_full_mesh.h",
    "85c3036540b91074581fca9e46844ecaa664410eeba7cf1af4305a3484590d5d",
)
DISPATCH_V3_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_dispatch_v3/op_kernel/arch35/moe_distribute_dispatch_v3_apt.cpp",
    "9495bd4fa3ea1ab35541d2cebe6b79e5d49566e06873a1b21e5e6e9418007c36",
)
COMBINE_V2_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h",
    "71c45e3ec2e8740fde3d5a15fdf1677c54394bdc968cffb1e2c3b81de71f4ff8",
)
COMBINE_V3_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_combine_v3/op_host/op_tiling/arch35/moe_distribute_combine_v3_tiling_a5.cpp",
    "f334e7aadfa7254525589f3f1510b36bdea7490cc74f4564cbaa61ba28cbd8a8",
)
SOURCE_REFS: Final[tuple[SourceRef, ...]] = (
    DISPATCH_V2_A5_SOURCE, DISPATCH_V3_A5_SOURCE, COMBINE_V2_A5_SOURCE, COMBINE_V3_A5_SOURCE,
)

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
COMM_QUANT_MODE_MX: Final[int] = 4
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


def combine_layout(width: int, *, dtype: str = "bf16") -> RowLayout:
    """Unquantized BF16/FP16 expert return; metadata is a separate input."""
    if dtype not in FLOAT_ROWS or not isinstance(width, int) or width < 1:
        raise ModelingError("mc2_combine_requires_positive_float_row")
    payload = math.ceil(width * dtype_bytes(dtype))
    blocks = math.ceil(payload / FRAME_PAYLOAD_BYTES)
    return RowLayout(width, dtype, dtype, "none", payload, payload, 0, 0, 0, 0, 0, blocks, blocks * FRAME_WIRE_BYTES, payload)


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
        return Slot.of(COMM_QUANT_MODE_PASSTHROUGH)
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


def ports_bytes(ports: tuple[TensorPortContract, ...], layouts: tuple[PhysicalTensorLayout, ...]) -> int:
    if ports:
        return sum(port.physical_bytes for port in ports if not port.onchip_ub_resident)
    return sum(layout.physical_bytes for layout in layouts)


def port_accesses(
    op: PhysicalKernelOp, ports: tuple[TensorPortContract, ...], amount: int, sector: int,
    direction: Literal["read", "write"],
) -> tuple[DirectionalHbmAccess, ...]:
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == "read" else "mte3"
    accesses: list[DirectionalHbmAccess] = []
    remaining = amount
    for port in ports:
        if remaining <= 0:
            break
        if port.onchip_ub_resident or not port.physical_bytes:
            continue
        size = min(remaining, port.physical_bytes)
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


def wire_row_geometry(
    spec: MoeDispatchKernelSpec, hw: ResolvedHardwareEnv, mode: int, *,
    combine: bool, framed: bool, aiv_count: int | None = None,
) -> tuple[int, int]:
    """Return ``(wire_bytes_per_row, blocks_per_token)`` for 480B+32B=512B framing."""
    row_dtype = row_format(spec.combine_dtype if combine else spec.dispatch_dtype)
    input_dtype = row_format(spec.dtype)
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
        if combine and framed:
            mx_in_flag = aiv_count is not None and aiv_count > 0 and spec.tokens < aiv_count
            comm_data = spec.hidden_size if mx_in_flag else (align_up(spec.hidden_size, MX_ALIGN_BYTES) + ceil(spec.hidden_size / MX_GROUP_SIZE))
            blocks = max(1, ceil(comm_data / FRAME_PAYLOAD_BYTES))
            return blocks * FRAME_WIRE_BYTES, blocks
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


@dataclass(frozen=True, slots=True)
class _Traffic:
    send: float = 0
    receive: float = 0
    busiest_peer: float = 0

    @property
    def directional_bytes(self) -> float:
        return max(self.send, self.receive)


def _flows_from_counters(
    sends: Mapping[int, int], receives: Mapping[int, int],
) -> tuple[tuple[DirectedPeerFlow, ...], tuple[DirectedPeerFlow, ...], _Traffic]:
    outgoing = tuple(DirectedPeerFlow(peer, amount) for peer, amount in sorted(sends.items()) if amount > 0)
    incoming = tuple(DirectedPeerFlow(peer, amount) for peer, amount in sorted(receives.items()) if amount > 0)
    return outgoing, incoming, _Traffic(sum(sends.values()), sum(receives.values()), max((*sends.values(), *receives.values()), default=0))


def resolve_peer_flows(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, row: int, *,
    combine: bool, gather: bool, status_per_peer: int = 0,
) -> tuple[tuple[DirectedPeerFlow, ...], tuple[DirectedPeerFlow, ...], _Traffic]:
    """Resolve directional peer send/receive flows strictly from routing & native matrices."""
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is None or len(group.ranks) < 2:
        return (), (), _Traffic()
    world, local = len(group.ranks), group.ranks.index(op.occurrence_key[2])
    if gather:
        per_peer = ceil(row * spec.tokens)
        sends = {peer: per_peer for peer in range(world) if peer != local and per_peer > 0}
        return _flows_from_counters(sends, dict(sends))
    matrix = spec.native_combine_peer_bytes if combine and spec.stage == "fused_dispatch_ffn_combine" else spec.native_peer_bytes
    if matrix:
        if len(matrix) != world or any(len(peers) != world for peers in matrix):
            raise ValueError("mc2_native_traffic_group_size_mismatch")
        row_sends, row_receives = matrix[local], tuple(peers[local] for peers in matrix)
        out_f = tuple(DirectedPeerFlow(p, ceil(row_sends[p])) for p in range(world) if p != local and row_sends[p] > 0)
        in_f = tuple(DirectedPeerFlow(p, ceil(row_receives[p])) for p in range(world) if p != local and row_receives[p] > 0)
        return out_f, in_f, _Traffic(ceil(sum(row_sends)), ceil(sum(row_receives)), ceil(max((*row_sends, *row_receives))))
    routing = spec.routing.value if spec.routing.present else None
    if (
        spec.variant == "megamoe_fused" and routing is not None
        and not routing.ordered_routes and not routing.uniform_source_assignments
        and routing.routing_policy == "balanced"
    ):
        declared = spec.combine_link_bytes if combine else spec.dispatch_link_bytes
        if declared > 0:
            per_peer = ceil(declared / (world - 1))
            flows = tuple(DirectedPeerFlow(peer, per_peer) for peer in range(world) if peer != local)
            return flows, flows, _Traffic(ceil(declared), ceil(declared), per_peer)
    if routing is None:
        if spec.tokens:
            raise ValueError("mc2_communication_requires_ordered_routes")
        return (), (), _Traffic()
    if not routing.ordered_routes and not routing.uniform_source_assignments and (spec.tokens or routing.global_routed_tokens):
        raise ValueError("mc2_communication_requires_ordered_routes")
    if routing.ep_world_size != world:
        raise ValueError("mc2_routing_group_size_mismatch")
    send_counts: Counter[int] = Counter()
    recv_counts: Counter[int] = Counter()
    if not routing.ordered_routes and routing.uniform_source_assignments:
        out_cnt, in_cnt, _ = routing.uniform_rank_traffic(local)
        s_peers, r_peers = (in_cnt, out_cnt) if combine else (out_cnt, in_cnt)
        for peer, count in enumerate(s_peers):
            if peer != local and count:
                send_counts[peer] += ceil(count * row)
        for peer, count in enumerate(r_peers):
            if peer != local and count:
                recv_counts[peer] += ceil(count * row)
    else:
        for route in routing.ordered_routes:
            src, dst = (route.destination_rank, route.source_rank) if combine else (route.source_rank, route.destination_rank)
            if src != dst:
                if src == local:
                    send_counts[dst] += row
                if dst == local:
                    recv_counts[src] += row
    if status_per_peer > 0:
        for peer in range(world):
            if peer != local:
                send_counts[peer] += status_per_peer
                recv_counts[peer] += status_per_peer
    elif spec.status_bytes > 0:
        for peer in list(send_counts):
            send_counts[peer] += spec.status_bytes
        for peer in list(recv_counts):
            recv_counts[peer] += spec.status_bytes
    return _flows_from_counters(send_counts, recv_counts)


def _routing_traffic(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, row: int, *,
    combine: bool, gather: bool, status_per_peer: int = 0,
) -> _Traffic:
    return resolve_peer_flows(op, spec, row, combine=combine, gather=gather, status_per_peer=status_per_peer)[2]


def _split_flows(flows: tuple[DirectedPeerFlow, ...], parts: int, idx: int) -> tuple[DirectedPeerFlow, ...]:
    out: list[DirectedPeerFlow] = []
    for flow in flows:
        base, rem = divmod(flow.byte_count, parts)
        if (chunk := base + (1 if idx < rem else 0)) > 0:
            out.append(DirectedPeerFlow(flow.peer_rank_index, chunk, flow.explicit_port))
    return tuple(out)


def _effective_window_bytes(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> int:
    if not (hw.runtime_env.present and op.hccl_group.present):
        return 0
    axis = op.hccl_group.value.group_id.partition(":")[0]
    return max(0, int(hw.runtime_env.value.effective_buffsize_bytes(axis))) if axis else 0


def _is_pure_sync_stage(stage: LeafStageSpec) -> bool:
    w = stage.work
    return not (
        w.aic_flops or w.aiv_ops or w.aiv_ops_by_dtype or w.extended or w.fabric_work
        or w.hbm_read_bytes or w.hbm_write_bytes or w.mte1_bytes or w.mte2_aic_bytes
        or w.mte2_aiv_bytes or w.mte3_bytes or w.fixpipe_bytes or w.aicpu_ms or stage.hbm_accesses
    )


def fold_pure_sync_stages(
    emission: WireExchangeEmission, *, extra_latency_ms_per_exchange: float = 0.0,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Fold pure-latency rendezvous/sync stages onto adjacent exchange stages and drop zero-work stubs."""
    if not emission.stages:
        return (), ()
    kept: list[LeafStageSpec] = []
    pending_ms = 0.0
    for stage in emission.stages:
        if _is_pure_sync_stage(stage):
            if stage.latency_ms > 0.0:
                if kept and kept[-1].work.extended:
                    kept[-1] = replace(kept[-1], latency_ms=kept[-1].latency_ms + stage.latency_ms)
                else:
                    pending_ms += stage.latency_ms
            continue
        if stage.work.extended:
            add_ms = pending_ms + extra_latency_ms_per_exchange
            pending_ms = 0.0
            kept.append(replace(stage, latency_ms=stage.latency_ms + add_ms) if add_ms > 0.0 else stage)
        else:
            kept.append(stage)
    if pending_ms > 0.0 and kept:
        kept[0] = replace(kept[0], latency_ms=kept[0].latency_ms + pending_ms)
    edges = tuple(SyncEdge(kept[i].stage_id, kept[i + 1].stage_id, "data") for i in range(len(kept) - 1))
    return tuple(kept), edges


def merge_wire_emission(
    stage_id: str, emission: WireExchangeEmission,
) -> tuple[LeafStageSpec | None, LeafStageSpec | None]:
    """Merge a wave's WireExchangeEmission into one exchange stage + optional nonzero AICPU stage."""
    if not emission.stages:
        return None, None
    aicpu_stage: LeafStageSpec | None = None
    tx_ports: defaultdict[FabricPortKey, float] = defaultdict(float)
    rx_ports: defaultdict[FabricPortKey, float] = defaultdict(float)
    aiv_by_dtype: defaultdict[ComputePrecision, float] = defaultdict(float)
    deliveries_map: defaultdict[str, float] = defaultdict(float)
    hbm_r = hbm_w = mte2_aiv = mte3 = lat_ms = 0.0
    placement: tuple[PipePlacement, ...] = ()
    for stage in emission.stages:
        w = stage.work
        if _is_pure_sync_stage(stage):
            lat_ms += stage.latency_ms
            continue
        if w.aicpu_ms > 0.0 and not w.extended:
            aicpu_stage = stage
            continue
        lat_ms += stage.latency_ms
        hbm_r, hbm_w = hbm_r + w.hbm_read_bytes, hbm_w + w.hbm_write_bytes
        mte2_aiv, mte3 = mte2_aiv + w.mte2_aiv_bytes, mte3 + w.mte3_bytes
        for dtype, ops in w.aiv_ops_by_dtype:
            aiv_by_dtype[dtype] += ops
        for term in w.extended:
            if term.fabric.present:
                port = term.fabric.value.port
                (tx_ports if port.direction == "tx" else rx_ports)[port] += term.amount
        for dlv in stage.deliveries:
            deliveries_map[dlv.counter_id] += dlv.amount
        if stage.placement and not placement:
            placement = stage.placement
    extended: tuple[PipeWorkTerm, ...] = (
        *(fabric_pipe_work("hccl_tx", amt, p, 0.0) for p, amt in tx_ports.items() if amt > 0.0),
        *(fabric_pipe_work("hccl_rx", amt, p, 0.0) for p, amt in rx_ports.items() if amt > 0.0),
    )
    if not extended and not aiv_by_dtype and not hbm_r and not hbm_w and lat_ms <= 0.0:
        return None, aicpu_stage
    work = ResourceWorkTerms(
        aiv_ops=sum(aiv_by_dtype.values()), aiv_ops_by_dtype=tuple(aiv_by_dtype.items()),
        mte2_aiv_bytes=mte2_aiv, mte3_bytes=mte3, hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w, extended=extended,
    )
    dlvs = tuple(DeliveryTerm(k, v) for k, v in deliveries_map.items() if v > 0.0)
    return LeafStageSpec(
        stage_id, work, latency_ms=lat_ms, latency_from_first_service=True,
        keep_empty=True, placement=placement, deliveries=dlvs,
    ), aicpu_stage


def emit_mc2_wire_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    outgoing: tuple[DirectedPeerFlow, ...], incoming: tuple[DirectedPeerFlow, ...], traffic: _Traffic, *,
    stage_prefix: str, collective: CollectiveKind, off_chip: bool, charge_startup: bool,
    routed_chunks: int = 1, status_bytes_per_peer: int = 0, active_aiv_units: int = 0,
    reduced_bytes: int = 0, reduce_precision: ComputePrecision = "bf16", reduce_block_bytes: int = 2,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float, FabricRouteBinding | None]:
    """Emit directional tx/rx wire stages via ``fabric_physics.py`` (never ``bidir``)."""
    if not traffic.directional_bytes and not outgoing and not incoming:
        return (LeafStageSpec(stage_prefix, keep_empty=True),), (), 0.0, None
    if not op.hccl_group.present or op.hccl_group.value.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=op.occurrence_key[2])
    comm_dtype = row_format(spec.combine_dtype if collective == "mc2_combine" else spec.dispatch_dtype)
    executor = resolve_hccl_executor(
        op, hw, route, collective=collective, payload_bytes=round(traffic.directional_bytes),
        dtype=comm_dtype, reduce_op="sum" if reduced_bytes > 0 else "none",
    )
    hierarchy = op.abi_binding.mc2_comm_alg == "hierarchy" or spec.mc2_comm_alg == "hierarchy"
    chunks = max(1, routed_chunks)
    rounds: list[WireRoundTraffic] = []
    for c_idx in range(chunks):
        c_out, c_in = _split_flows(outgoing, chunks, c_idx), _split_flows(incoming, chunks, c_idx)
        base_r, rem_r = divmod(reduced_bytes, chunks)
        c_red = base_r + (1 if c_idx < rem_r else 0)
        tag = f"{stage_prefix}_{c_idx}" if chunks > 1 else stage_prefix
        st_b = status_bytes_per_peer if c_idx == 0 else 0
        if hierarchy:
            rounds.append(WireRoundTraffic(f"{tag}_local", c_out, c_in, status_bytes_per_peer=st_b))
            rounds.append(WireRoundTraffic(f"{tag}_remote", c_out, c_in, reduced_bytes=c_red))
        else:
            rounds.append(WireRoundTraffic(tag, c_out, c_in, reduced_bytes=c_red, status_bytes_per_peer=st_b))
    options = WireExchangeOptions(
        collective=collective, captured=op.capture_mode == "aclgraph_full",
        slice_window_bytes=_effective_window_bytes(op, hw), charge_startup=charge_startup,
        charge_memory_copy=off_chip, reduce_precision=reduce_precision,
        reduce_elements_per_block=1, reduce_block_bytes=max(1, reduce_block_bytes),
        active_aiv_units=active_aiv_units,
    )
    emission = emit_wire_exchange_stages(route, executor, rounds, options)
    extra_bar_ms = (route.aiv_barrier_us / 1_000.0) / _HIERARCHY_HOP_LEVELS if hierarchy else 0.0
    stages, edges = fold_pure_sync_stages(emission, extra_latency_ms_per_exchange=extra_bar_ms)
    return stages, edges, emission.link_floor_us, route


def _resolve_expert_totals(spec: MoeDispatchKernelSpec, ep: int) -> tuple[int, int, int]:
    routing = spec.routing.value if spec.routing.present else None
    if routing is not None and routing.num_physical_experts > 0:
        total = routing.num_physical_experts
    elif routing is not None and routing.per_expert_token_counts:
        total = len(routing.per_expert_token_counts) * max(1, ep)
    else:
        total = max(1, ep)
    per_rank = max(1, total // max(1, ep))
    return total, per_rank, max(1, ep * per_rank)


def _dispatch_v3_core_partition(
    tokens: float, top_k: int, total_experts: int, rscv_status_num: int, ep: int, n_aiv: int, *,
    enable_group_send: bool,
) -> tuple[bool, tuple[int, ...], tuple[int, ...], tuple[int, ...], int]:
    """Compute A5 DispatchV3 serial/parallel mode and active AIV core masks."""
    use_serial = (tokens <= SERIAL_MODE_MAX_BS_PER_RANK) and (ep < SERIAL_MODE_MAX_EP_WORLD_SIZE)
    if n_aiv < 2:
        owners = tuple(range(max(0, n_aiv)))
        return use_serial, owners, owners, owners, max(1, n_aiv)
    if use_serial:
        n_cumsum, n_moe_send = min(n_aiv, rscv_status_num), n_aiv
        count_owners = tuple(range(max(1, n_cumsum)))
    else:
        n_cumsum = min(max(1, total_experts // EXPERTS_PER_COUNT_CORE_TARGET), max(1, n_aiv // 2), MAX_COUNT_CORES, rscv_status_num)
        group_send = enable_group_send and ep > GROUP_SEND_MIN_GROUPS * GROUP_SEND_RANK_NUM and ep % GROUP_SEND_RANK_NUM == 0
        n_send_pool = max(1, n_aiv - n_cumsum) if (group_send or (n_aiv - n_cumsum) < ALL_TO_ALL_MAX_CORE_NUM) else ALL_TO_ALL_MAX_CORE_NUM
        n_moe_send, count_owners = n_send_pool, tuple(range(n_send_pool, n_aiv))
    assignments = max(0.0, tokens * top_k)
    n_active_send = (
        (max(1, min(n_moe_send, ceil(assignments))) if assignments > 0 else 1)
        if tokens < _LOW_BATCH_SEND_FACTOR * n_moe_send else n_moe_send
    )
    if rscv_status_num > 0 and assignments > 0:
        expected_nonempty = rscv_status_num * (1.0 - (1.0 - 1.0 / rscv_status_num) ** assignments)
        n_active_drain = max(1, min(n_aiv, rscv_status_num, ceil(expected_nonempty)))
    else:
        n_active_drain = 1
    return use_serial, tuple(range(n_active_send)), count_owners, tuple(range(n_active_drain)), max(1, n_cumsum)


def _combine_v3_core_partition(
    tokens: float, received_rows: int, blocks_per_token: int, n_aiv: int, *, subtoken_slice: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Compute A5 CombineV3 send, early-recv, and late-recv AIV owner masks."""
    if n_aiv < 2:
        owners = tuple(range(max(0, n_aiv)))
        return owners, owners, ()
    max_bs = max(1, ceil(tokens))
    recv_limit = min(COMBINE_MAX_RECV_AIV, max(1, n_aiv // 2))
    send_aiv = max(1, min(max(1, n_aiv - max(1, min(max_bs, recv_limit))), max(1, received_rows)))
    recv_aiv = max(1, n_aiv - send_aiv)
    if subtoken_slice:
        recv_aiv = min(max(1, n_aiv - 1), max(recv_aiv, min(max_bs * max(1, blocks_per_token), recv_limit)))
        send_aiv = max(1, min(max(1, n_aiv - recv_aiv), max(1, received_rows)))
        recv_units = max(1, ceil(tokens * max(1, blocks_per_token)))
    else:
        recv_units = max_bs
    active_recv = max(1, min(recv_aiv, recv_units))
    late_count = min(send_aiv, max(0, recv_units - active_recv))
    return tuple(range(send_aiv)), tuple(range(n_aiv - active_recv, n_aiv)), tuple(range(late_count)) if late_count else ()


def _quantize_ops(op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, mode: int, *, combine: bool, gather: bool) -> float:
    materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
    int8_dispatch = not (combine or gather) and mode == COMM_QUANT_MODE_INT8
    quantizes = mode == COMM_QUANT_MODE_MX or (mode == COMM_QUANT_MODE_INT8 and not combine)
    quant = COMM_QUANT_OPS_PER_ELEMENT * spec.tokens * spec.hidden_size if quantizes and not materialized else 0.0
    if int8_dispatch and not materialized:
        quant = spec.tokens * (INT8_QUANT_OPS * spec.hidden_size - 1)
    if combine and mode == COMM_QUANT_MODE_MX:
        quant += (spec.routing.value.local_received_tokens if spec.routing.present else spec.tokens) * spec.hidden_size
    return float(quant)


def _aiv_count(hw: ResolvedHardwareEnv) -> int:
    if hw.microarch.present:
        return hw.microarch.value.aiv_count
    return hw.dispatch_envelope.value.aiv_count if hw.dispatch_envelope.present else 0


def _build_a5_dispatch_v3(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int, quantize: float,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    ep = len(op.hccl_group.value.ranks) if op.hccl_group.present else 1
    n_aiv = _aiv_count(hw)
    routing = spec.routing.value if spec.routing.present else None
    top_k = routing.top_k if routing is not None else spec.top_k
    total_experts, experts_per_rank, rscv_status_num = _resolve_expert_totals(spec, ep)
    use_serial, send_owners, count_owners, drain_owners, n_cumsum = _dispatch_v3_core_partition(
        spec.tokens, top_k, total_experts, rscv_status_num, ep, n_aiv, enable_group_send=spec.enable_group_send,
    )
    wire, blocks_per_tok = wire_row_geometry(spec, hw, mode, combine=False, framed=True, aiv_count=n_aiv)
    status_per_peer_record = experts_per_rank * EXPERT_STATUS_RECORD_BYTES
    status_per_peer = 0 if spec.native_peer_bytes else status_per_peer_record
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=False, gather=False, status_per_peer=status_per_peer)
    wire_stages, wire_edges, link_us, route = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_dispatch",
        off_chip=True, charge_startup=True, routed_chunks=spec.internal_chunks,
        status_bytes_per_peer=status_per_peer_record, active_aiv_units=len(send_owners),
    )
    sector, die = (hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1), op.occurrence_key[2]
    status_b = rscv_status_num * EXPERT_STATUS_RECORD_BYTES
    cumsum_b = (n_cumsum if use_serial else n_cumsum * n_cumsum) * UB_ALIGN_BYTES
    ready_b = 0 if use_serial else max(1, n_aiv) * n_cumsum * UB_ALIGN_BYTES
    s_read, s_write = status_b + cumsum_b + ready_b, status_b + cumsum_b + ready_b + total_experts * EXPERT_STATUS_RECORD_BYTES
    s_ops = float(rscv_status_num * _STATUS_POLL_VECTOR_OPS_PER_EXPERT + n_cumsum * _COUNT_SYNC_RECORD_ELEMS * (1 if use_serial else max(1, n_aiv)))
    count_stage = LeafStageSpec(
        "dispatch_count_cumsum",
        ResourceWorkTerms(aiv_ops=s_ops, aiv_ops_by_dtype=(("fp32", s_ops),), hbm_read_bytes=s_read, hbm_write_bytes=s_write, mte2_aiv_bytes=s_read, mte3_bytes=s_write),
        latency_ms=route.aiv_barrier_us / 1_000.0 if route is not None else 0.0,
        placement=aiv_triple_placement(count_owners),
    )
    send_stage = LeafStageSpec(
        "dispatch_send",
        ResourceWorkTerms(hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        placement=aiv_triple_placement(send_owners),
        hbm_accesses=port_accesses(op, op.input_ports, ingress, sector, "read"),
    )
    recv_rows = routing.local_received_tokens if routing is not None else ceil(spec.tokens * top_k)
    flag_b = recv_rows * blocks_per_tok * FRAME_FLAG_BYTES
    f_read, f_write = _flag_accesses(die, flag_b, sector)
    drain_stage = LeafStageSpec(
        "dispatch_local_copy",
        ResourceWorkTerms(hbm_read_bytes=flag_b, hbm_write_bytes=egress + flag_b, mte2_aiv_bytes=flag_b, mte3_bytes=egress + flag_b),
        placement=aiv_triple_placement(drain_owners),
        hbm_accesses=(*f_read, *port_accesses(op, op.output_ports, egress, sector, "write"), *f_write),
    )
    edges = list(wire_edges)
    if use_serial:
        edges.append(SyncEdge(count_stage.stage_id, send_stage.stage_id, "control"))
    edges.extend((
        SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data"),
        SyncEdge(wire_stages[-1].stage_id, drain_stage.stage_id, "data"),
        SyncEdge(count_stage.stage_id, drain_stage.stage_id, "control"),
    ))
    return (count_stage, send_stage, *wire_stages, drain_stage), tuple(edges), link_us


def _combine_recv_stage(
    stage_id: str, ops: float, flag_b: int, egress: int, owners: tuple[int, ...],
    accesses: tuple[DirectionalHbmAccess, ...] = (),
) -> LeafStageSpec:
    work = ResourceWorkTerms(
        aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),) if ops else (),
        hbm_read_bytes=flag_b, hbm_write_bytes=egress + flag_b, mte2_aiv_bytes=flag_b, mte3_bytes=egress + flag_b,
    )
    return LeafStageSpec(stage_id, work, placement=aiv_triple_placement(owners), hbm_accesses=accesses)


def _build_a5_combine_v3(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int, quantize: float,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    n_aiv = _aiv_count(hw)
    routing = spec.routing.value if spec.routing.present else None
    top_k = routing.top_k if routing is not None else spec.top_k
    recv_rows = routing.local_received_tokens if routing is not None else ceil(spec.tokens * top_k)
    wire, blocks_per_tok = wire_row_geometry(spec, hw, mode, combine=True, framed=True, aiv_count=n_aiv)
    subtoken_slice = (mode == COMM_QUANT_MODE_PASSTHROUGH) or (mode == COMM_QUANT_MODE_MX and n_aiv > 0 and spec.tokens < n_aiv)
    send_owners, early_owners, late_owners = _combine_v3_core_partition(
        spec.tokens, recv_rows, blocks_per_tok, n_aiv, subtoken_slice=subtoken_slice,
    )
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=True, gather=False)
    wire_stages, wire_edges, link_us, _ = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_combine",
        off_chip=True, charge_startup=True, routed_chunks=spec.internal_chunks, active_aiv_units=len(send_owners),
    )
    sector, die = (hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1), op.occurrence_key[2]
    flag_b = ceil(spec.tokens * top_k) * blocks_per_tok * FRAME_FLAG_BYTES
    total_ops = float(
        spec.hidden_size * spec.tokens * (2 * top_k - 1)
        + spec.tokens * align_up(top_k * blocks_per_tok * _COMBINE_FLAG_ELEMS_PER_BLOCK, _COMBINE_FLAG_MASK_LANES)
    )
    send_stage = LeafStageSpec(
        "combine_send",
        ResourceWorkTerms(hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        placement=aiv_triple_placement(send_owners), hbm_accesses=port_accesses(op, op.input_ports, ingress, sector, "read"),
    )
    edges = [*wire_edges, SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data")]
    if late_owners:
        frac = len(early_owners) / (len(early_owners) + len(late_owners))
        e_eg, e_fl, e_op = round(egress * frac), round(flag_b * frac), total_ops * frac
        ef_r, ef_w = _flag_accesses(die, e_fl, sector)
        early = _combine_recv_stage("combine_early_recv", e_op, e_fl, e_eg, early_owners, (*ef_r, *port_accesses(op, op.output_ports, e_eg, sector, "write"), *ef_w))
        late = _combine_recv_stage("combine_late_recv", total_ops - e_op, flag_b - e_fl, egress - e_eg, late_owners)
        edges.extend((
            SyncEdge(wire_stages[-1].stage_id, early.stage_id, "data"),
            SyncEdge(send_stage.stage_id, late.stage_id, "control"),
            SyncEdge(wire_stages[-1].stage_id, late.stage_id, "data"),
        ))
        return (send_stage, *wire_stages, early, late), tuple(edges), link_us
    rf_r, rf_w = _flag_accesses(die, flag_b, sector)
    recv_stage = _combine_recv_stage("combine_early_recv", total_ops, flag_b, egress, early_owners, (*rf_r, *port_accesses(op, op.output_ports, egress, sector, "write"), *rf_w))
    edges.append(SyncEdge(wire_stages[-1].stage_id, recv_stage.stage_id, "data"))
    return (send_stage, *wire_stages, recv_stage), tuple(edges), link_us


def build_ep_dispatch_combine_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, *, combine: bool, gather: bool,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build unfused EP MC2 Dispatch/Combine or Gather/Scatter leaf stages."""
    abi = op.abi_binding
    ingress = ports_bytes(op.input_ports, op.inputs) if (op.input_ports or op.inputs) else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.dtype))
    mode = abi.comm_quant_mode.value if abi.comm_quant_mode.present else spec.comm_quant_mode
    int8_dispatch = not (combine or gather) and mode == COMM_QUANT_MODE_INT8
    out_row = spec.hidden_size + FP32_SCALE_BYTES if int8_dispatch else row_bytes(spec.hidden_size, spec.combine_dtype if combine else spec.dispatch_dtype)
    if op.output_ports or op.outputs:
        egress = ports_bytes(op.output_ports, op.outputs)
    else:
        egress = ceil((spec.tokens if combine or not spec.routing.present else spec.routing.value.local_received_tokens) * out_row)
    quantize = _quantize_ops(op, spec, mode, combine=combine, gather=gather)
    if hw.soc_arch == "A5" and not gather:
        return (_build_a5_combine_v3 if combine else _build_a5_dispatch_v3)(op, hw, spec, mode, ingress, egress, quantize)
    wire, _ = wire_row_geometry(spec, hw, mode, combine=combine, framed=not gather)
    routing = spec.routing.value if spec.routing.present else None
    a3_fullmesh = (
        hw.soc_arch == "A3" and not (combine or gather)
        and (abi.mc2_comm_alg in {"fullmesh", "fullmesh_v2"} or spec.mc2_comm_alg == "fullmesh_v2")
        and routing is not None and not spec.native_peer_bytes
    )
    status_per_peer = (
        (spec.status_bytes if spec.status_bytes > 0 else UB_ALIGN_BYTES * len(routing.per_expert_token_counts))
        if a3_fullmesh and routing is not None else 0
    )
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=combine, gather=gather, status_per_peer=status_per_peer)
    collective: CollectiveKind = ("reduce_scatter" if combine else "allgather") if gather else ("mc2_combine" if combine else "mc2_dispatch")
    wire_stages, wire_edges, link_us, _ = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective=collective,
        off_chip=True, charge_startup=True, routed_chunks=spec.internal_chunks, status_bytes_per_peer=status_per_peer,
    )
    top_k = routing.top_k if routing is not None else spec.top_k
    reduction = float(spec.hidden_size * spec.tokens * (2 * top_k - 1)) if combine else 0.0
    sector = hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1
    issue = LeafStageSpec(
        "issue_done",
        ResourceWorkTerms(hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        hbm_accesses=port_accesses(op, op.input_ports, ingress, sector, "read"),
    )
    drain = LeafStageSpec(
        "drain_done",
        ResourceWorkTerms(aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (), hbm_write_bytes=egress, mte3_bytes=egress),
        hbm_accesses=port_accesses(op, op.output_ports, egress, sector, "write"),
    )
    edges = (SyncEdge(issue.stage_id, wire_stages[0].stage_id, "data"), *wire_edges, SyncEdge(wire_stages[-1].stage_id, drain.stage_id, "data"))
    return (issue, *wire_stages, drain), edges, link_us
