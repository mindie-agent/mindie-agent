# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure L2 SSA port, shape, dtype, and communication-group geometry queries.

[Role] Inspect typed SSA ``LogicalOpNode`` ports, layouts, dtypes, and rank
  communication groups for collectives, sharding, directed transport, semantic
  regions, and contraction operand binding.
[Invariants] Strictly L2; operates exclusively on pure SSA ``LogicalOpNode`` graphs.
[Timeouts & Locks] Finite in-memory scans; no locks or I/O.
[Side-Effect Policy] Read-only queries.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, SupportsIndex, SupportsInt, TypeGuard, TypeVar

from mindie_agent.sim.ir.bindings import DTypeCode, PortName, domain_id_text
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.parallel import (
    MESH_AXES,
    ParallelSpec,
)

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.types import MeshAxisName
    from mindie_agent.sim.prediction.collectives.topology import Topology

_Scope = Literal["target", "draft", "vision", "diffusion"]
_DRAFT_SCOPES = frozenset({"draft", "mtp", "dspark", "standalone_draft"})
_VISION_FAMILIES = frozenset({
    "aligner_w1", "aligner_w1_bias", "aligner_w2", "aligner_w2_bias",
    "patchmergerv2_proj0", "patchmergerv2_proj2", "spatial_merge_concat",
    "temporal_pool_spatial_merge", "deepstack_feature_concat",
})
_COLLECTIVE_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul", "all_gather_matmul",
    "engram_ids", "engram_broadcast", "kv_offload_exchange",
})
_SIBLING_PROJECTION_FAMILIES = frozenset({
    "qkv_projection", "gate_up_projection", "gate_projection", "projection", "index_projection", "gemm",
})
_PACKED_SIBLING_FAMILIES = frozenset({"qkv_projection", "gate_up_projection"})
_LOCAL_TP_ROW_ROLES = frozenset({"attention_output", "linear_output", "dense_mlp_down", "shared_expert_down"})
_LOGITS_LINEAR_ROLES = frozenset({"logits", "draft_logits"})
_LOGITS_PORT = PortName("logits")
_DEFAULT_LAYOUT_STRIDED = "strided"
_DEFAULT_PORT_OUT = "out"
_DEFAULT_PORT_OUTPUT = "output"
_GEMM_SHAPE_RANK = 3
_MATRIX_2D_RANK = 2
_PAIR_LEN = 2
_BITS_PER_BYTE = 8
_FP4_BITS = 4
_FP16_BITS = 16
_FP32_BITS = 32
_MX_BLOCK_GROUP = 32
_FRACTAL_NZ_M0 = 16
_MAX_EXPLICIT_STRIDE_ROWS = 256
_CEIL_EPS = 1e-12
_INT_ROW_TOL = 1e-9
_VALID_QUANT_PAYLOAD_BITS = frozenset({_FP4_BITS, _BITS_PER_BYTE, _FP16_BITS, _FP32_BITS})
_VALID_QUANT_SCALE_BITS = frozenset({_BITS_PER_BYTE, _FP16_BITS, _FP32_BITS})
_SCALE_PORT_NAMES = frozenset({
    "scale", "scales", "x_scale", "input_scale", "activation_scales",
    "output_scale", "output_scales", "scale_out", "scales_out",
})
_SCALE_FORMAT_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "none": "", "ue8m0": "fp8_e8m0", "uint64": "int64",
    "packed_int64_fp32": "int64", "packed_uint64_fp32": "int64",
})
_COMPOSITE_MX_PAYLOAD_BYTES: Mapping[str, float] = MappingProxyType({
    "mxfp8": 1.0, "mx_fp8": 1.0, "mxfp8_e4m3": 1.0,
    "mxfp4": 0.5, "mx_fp4": 0.5, "mxfp4_e2m1": 0.5,
})


def _mx_quant_format(format_id: str, bits: int) -> QuantFormatSpec:
    return QuantFormatSpec(
        format_id=format_id, payload_bits=bits, activation_bits=bits,
        scale_dtype=DTypeCode.FP8_E8M0, scale_elem_bits=_BITS_PER_BYTE, group_shape=(1, _MX_BLOCK_GROUP),
    )


_MXFP8_QUANT_FORMAT = _mx_quant_format("mxfp8", _BITS_PER_BYTE)
_MXFP4_QUANT_FORMAT = _mx_quant_format("mxfp4", _FP4_BITS)
_COMPOSITE_MX_QUANT_FORMATS: Mapping[str, QuantFormatSpec] = MappingProxyType({
    "mxfp8": _MXFP8_QUANT_FORMAT, "mx_fp8": _MXFP8_QUANT_FORMAT, "mxfp8_e4m3": _MXFP8_QUANT_FORMAT,
    "mxfp4": _MXFP4_QUANT_FORMAT, "mx_fp4": _MXFP4_QUANT_FORMAT, "mxfp4_e2m1": _MXFP4_QUANT_FORMAT,
})
_FRACTAL_NZ_C0_BY_BITS: Mapping[int, int] = MappingProxyType({32: 8, 16: 16, 8: 32, 4: 64})
_LOCAL_TP_AXES = frozenset({"etp", "tp_x_pcp", "local_tp"})
_DCP_SUB_AXES = frozenset({"dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a"})
_CP_AXES = frozenset({"cp", *_DCP_SUB_AXES})
_STATISTICAL_TRAFFIC_MODELS = frozenset({
    "probability_moments", "declared_peer_expectation",
    "conditional_source_destination_marginals", "conditional_uniform_destination",
})
_REALIZED_ROUTING_BASES = frozenset({
    "explicit_token_routing_integer", "source_force_eplb_masked_integer_counts",
    "exact_local", "explicit_peer_counts",
})
_NO_TENSOR_OUT_FAMILIES = frozenset({"barrier", "sampling", "acceptance", "token_commit"})
_PARAM_TAG_EXEMPT_FAMILIES = frozenset({"embedding", "logits", "lm_head", "engram_gather"})
_EP_EXCHANGE_FAMILIES = frozenset({
    "alltoall", "alltoallv", "mc2_transport", "mc2_protocol", "mc2_combine", "moe_dispatch", "moe_combine",
})
_Value = TypeVar("_Value")


def _is_mesh_axis_name(value: str) -> TypeGuard[MeshAxisName]:
    return value in MESH_AXES



def _field_int(value: _Value) -> int:
    if isinstance(value, (int, float, str, bytes, bytearray, memoryview, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'")


def _node_family(node: LogicalOpNode) -> str:
    if node.semantic_kind == "custom" and node.execution.lowering.semantic_family.present:
        return node.execution.lowering.semantic_family.value.value
    return node.semantic_kind


def _transport(node: LogicalOpNode) -> TransportExecutionDeclaration:
    return node.execution.transport.value_or(TransportExecutionDeclaration())


def _collective_execution(node: LogicalOpNode) -> CollectiveExecutionDeclaration:
    return _transport(node).collective.value_or(CollectiveExecutionDeclaration())


def _expansion_mode(node: LogicalOpNode) -> str | None:
    mode = _collective_execution(node).hccl_expansion_mode
    if mode.present:
        return "AI_CPU" if mode.value == "AICPU" else mode.value
    core = node.execution.lowering.execution_core.text_or("")
    return core if core == "CCU_SCHED" else None


def _node_scope(node: LogicalOpNode, *, default_scope: _Scope) -> _Scope:
    if default_scope == "diffusion":
        return "diffusion"
    if (node.role == "draft"
            or (node.capture.present and node.capture.value.producer_scope in _DRAFT_SCOPES)):
        return "draft"
    fam = _node_family(node)
    if (node.role == "vision_encode" or node.execution.lowering.structure_block == Slot.of("vision")
            or fam == "vision" or fam.startswith("vision_") or "merger" in fam or fam in _VISION_FAMILIES):
        return "vision"
    return default_scope


def _resolve_mesh_axis_and_width(
    raw_axis: str, parallel: ParallelSpec, sharding: OpShardingContract,
) -> tuple[MeshAxisName, int]:
    axis = raw_axis.strip().lower()
    explicit_w = sharding.comm_group_size.value_or(0)
    if axis in {"", "local", "replicated"}:
        return "replicated", 1
    if axis in _LOCAL_TP_AXES:
        return "local_tp", max(1, explicit_w if explicit_w else (int(parallel.etp) if axis == "etp" else int(parallel.tp)))
    if axis in _CP_AXES:
        if axis == "dcp_tp":
            return "dcp", max(1, explicit_w if explicit_w else sharding.tp.value_or(parallel.dcp_tp_gather))
        if axis == "dcp_pcp":
            return "dcp", max(1, explicit_w if explicit_w else sharding.pcp.value_or(parallel.dcp_pcp_factor))
        if axis == "dcp_dp":
            return "dcp", max(1, explicit_w if explicit_w else sharding.dp.value_or(parallel.dcp_dp_width))
        if axis == "dcp_a2a":
            default_a2a = int(parallel.dcp_tp_gather) * int(parallel.dcp_dp_width)
            return "dcp", max(1, explicit_w if explicit_w else sharding.dcp_degree.value_or(default_a2a))
        use_pcp = int(parallel.pcp) > 1 and int(parallel.dcp) <= 1
        return ("pcp" if use_pcp else "dcp"), max(1, explicit_w if explicit_w else (int(parallel.pcp) if use_pcp else int(parallel.dcp)))
    mesh: MeshAxisName = axis if _is_mesh_axis_name(axis) else "tp"
    default_widths: dict[MeshAxisName, int] = {
        "dp": int(parallel.dp), "pp": int(parallel.pp), "tp": int(parallel.tp), "pcp": int(parallel.pcp),
        "dcp": int(parallel.dcp), "ep": int(parallel.ep), "local_tp": int(parallel.tp), "replicated": 1,
    }
    return mesh, max(1, explicit_w if explicit_w else default_widths[mesh])


def _node_declared_wire_bytes(node: LogicalOpNode) -> float | None:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    work = node.execution.lowering.resource_work
    if work.present and work.value.hccl_bytes > 0.0:
        return float(work.value.hccl_bytes)
    if (
        _transport(node).mc2_phase.present
        or node.execution.moe.megamoe_geometry.present
        or node.semantic_kind == "megamoe"
    ):
        return derive_node_link_bytes(node)
    return None


def _is_collective_node(node: LogicalOpNode) -> bool:
    fam = _node_family(node)
    if fam == "barrier":
        return False
    if fam in _COLLECTIVE_FAMILIES:
        return True
    declared = _node_declared_wire_bytes(node)
    return declared > 0.0 if declared is not None else (node.sharding.collective.present or node.sharding.peer_traffic.present)


def _payload_elem_bytes(dtype_str: str) -> float:
    norm = dtype_str.strip().lower()
    return _COMPOSITE_MX_PAYLOAD_BYTES[norm] if norm in _COMPOSITE_MX_PAYLOAD_BYTES else float(dtype_bytes(dtype_str))


def _scale_dtype_text(quant: OpQuantContract, port: TensorGeometry | None = None) -> str:
    if port is not None and port.dtype.present:
        raw = port.dtype.value.value
    elif quant.scale_dtype.present:
        raw = quant.scale_dtype.value.value
    else:
        raw = quant.activation_scale_format.text_or("")
    norm = raw.strip().lower()
    return lookup_or(_SCALE_FORMAT_DTYPE_ALIASES, norm, raw)


def _layout_wire_shape(layout: TensorLayoutDeclaration) -> tuple[int, ...]:
    slot = layout.storage_shape if (layout.storage_shape.present and layout.storage_shape.value) else layout.shape
    return tuple(max(0, dim) for dim in slot.value) if (slot.present and slot.value) else ()


def _geometry_shape(port: TensorGeometry) -> tuple[int, ...]:
    wire = _layout_wire_shape(port.layout.value) if port.layout.present else ()
    if wire:
        return wire
    return tuple(max(0, dim) for dim in port.shape.value) if (port.shape.present and port.shape.value) else ()


def _primary_tensor_port(ports: Sequence[TensorGeometry]) -> TensorGeometry | None:
    non_scale = next((p for p in ports if p.port.value not in _SCALE_PORT_NAMES and _geometry_shape(p)), None)
    if non_scale is not None:
        return non_scale
    any_shaped = next((p for p in ports if _geometry_shape(p)), None)
    return any_shaped if any_shaped is not None else (ports[0] if ports else None)


def _paired_scale_port(
    node: LogicalOpNode, *, prefer_outputs: bool = False,
) -> tuple[TensorGeometry, TensorGeometry] | None:
    """Return ``(payload_port, scale_port)`` when typed ports declare an explicit SSA scale tensor."""
    groups = (node.ports.tensor_outputs, node.ports.tensor_inputs) if prefer_outputs else (node.ports.tensor_inputs, node.ports.tensor_outputs)
    for group in groups:
        if len(group) < _PAIR_LEN:
            continue
        payload = next((p for p in group if p.port.value not in _SCALE_PORT_NAMES), None)
        scale = next((p for p in group if p.port.value in _SCALE_PORT_NAMES and _geometry_shape(p)), None)
        if payload is not None and scale is not None:
            return payload, scale
    return None


def _typed_port_shape(
    ports: Sequence[TensorGeometry], layout: Slot[TensorLayoutDeclaration], shape_slot: Slot[tuple[int, ...]],
) -> tuple[int, ...]:
    primary = _primary_tensor_port(ports)
    if primary is not None and (shape := _geometry_shape(primary)):
        return shape
    if layout.present and (shape := _layout_wire_shape(layout.value)):
        return shape
    return tuple(max(0, dim) for dim in shape_slot.value) if (shape_slot.present and shape_slot.value) else ()


def _typed_input_shape(node: LogicalOpNode) -> tuple[int, ...]:
    shape = _typed_port_shape(node.ports.tensor_inputs, node.ports.source_layout, node.ports.input_shape)
    if shape:
        return shape
    return tuple(max(0, dim) for dim in node.logical_inputs[0].shape) if (node.logical_inputs and node.logical_inputs[0].shape) else ()


def _typed_output_shape(node: LogicalOpNode) -> tuple[int, ...]:
    shape = _typed_port_shape(node.ports.tensor_outputs, node.ports.output_layout, node.ports.output_shape)
    if shape:
        return shape
    return tuple(max(0, dim) for dim in node.logical_outputs[0].shape) if (node.logical_outputs and node.logical_outputs[0].shape) else ()


def _node_raw_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.logical_outputs and node.logical_outputs[0].shape:
        return tuple(max(0, dim) for dim in node.logical_outputs[0].shape)
    if node.logical_inputs and node.logical_inputs[0].shape:
        return tuple(max(0, dim) for dim in node.logical_inputs[0].shape)
    return ()


def _explicit_matrix_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return tuple(max(0, dim) for dim in node.execution.matrix.value.matrix_shape.value)
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (max(0, geo.m), max(0, geo.n), max(0, geo.k))
    return ()


def _node_primary_dtype_text(node: LogicalOpNode) -> str:
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    primary = _primary_tensor_port(node.ports.tensor_outputs if node.ports.tensor_outputs else node.ports.tensor_inputs)
    if primary is not None and primary.dtype.present:
        return primary.dtype.value.value
    return node.logical_inputs[0].dtype.value if node.logical_inputs else ""


def _resolve_collective_dtype_token(node: LogicalOpNode) -> str:
    """Resolve raw collective wire dtype token, preferring explicit SSA payload port dtypes."""
    paired = _paired_scale_port(node, prefer_outputs=_node_family(node) == "allgather")
    if paired is not None and paired[0].dtype.present:
        return _require_port_dtype(paired[0].dtype.value.value, f"collective_payload_dtype_required:{node.op_id}")
    raw = _node_primary_dtype_text(node)
    if not raw and node.quant.payload_dtype.present:
        raw = node.quant.payload_dtype.value.value
    if not raw:
        raw = node.quant.output_format.text_or("")
    if not raw and node.quant.comm_dtype.present:
        raw = node.quant.comm_dtype.value.value
    return _require_port_dtype(raw, f"collective_payload_dtype_required:{node.op_id}")


def _resolve_collective_elem_bytes(node: LogicalOpNode) -> float:
    return _payload_elem_bytes(_resolve_collective_dtype_token(node))


def _resolve_collective_shape_logical(node: LogicalOpNode, width: int) -> tuple[int, ...]:
    """Resolve global activation shape for a collective SSA node from typed port geometry."""
    fam, raw = _node_family(node), _node_raw_shape(node)
    if fam == "matmul_reduce_scatter":
        if node.ports.input_shape.present and len(node.ports.input_shape.value) == _MATRIX_2D_RANK:
            return tuple(max(0, dim) for dim in node.ports.input_shape.value)
        mat = _explicit_matrix_shape(node)
        if len(mat) >= _GEMM_SHAPE_RANK:
            return (mat[0], mat[1])
        if len(raw) >= _GEMM_SHAPE_RANK:
            return (raw[0], raw[1])
        has_port_out = bool(node.ports.tensor_outputs or node.ports.output_layout.present or node.ports.output_shape.present)
        if raw and not has_port_out:
            return raw
        typed_out = _typed_port_shape(node.ports.tensor_outputs, node.ports.output_layout, node.ports.output_shape)
        eff_out = typed_out if typed_out else raw
        return (eff_out[0] * width, *eff_out[1:]) if (eff_out and width > 1) else eff_out
    if fam in {"allgather_matmul", "all_gather_matmul"}:
        mat = _explicit_matrix_shape(node)
        if len(mat) >= _GEMM_SHAPE_RANK:
            return (mat[0], mat[2])
        return (raw[0], raw[2]) if len(raw) >= _GEMM_SHAPE_RANK else raw
    if fam == "reduce_scatter":
        if typed_in := _typed_input_shape(node):
            return typed_in
        if raw and width > 1 and (node.sharding.local_tp_applied.value_or(False) or node.sharding.sequence_parallel.present):
            return (raw[0] * width, *raw[1:])
        return raw
    if fam == "allgather":
        if typed_out := _typed_port_shape(node.ports.tensor_outputs, node.ports.output_layout, node.ports.output_shape):
            return typed_out
        if raw:
            return raw
        typed_in = _typed_input_shape(node)
        return (typed_in[0] * width, *typed_in[1:]) if (typed_in and width > 1) else ()
    if fam == "alltoall" and width > 1:
        if _collective_axis(node).strip().lower() == "dcp_a2a" and raw:
            eb = _resolve_collective_elem_bytes(node)
            api_b = node.execution.memory.api_bytes_per_rank.value_or(0.0)
            if raw[0] == width and eb > 0.0 and api_b > 0.0 and math.isclose(math.prod(raw) * eb, api_b):
                return (width, *raw)
            if node.execution.memory.row_bytes.present:
                row_bytes = node.execution.memory.row_bytes.value
                if eb > 0.0 and row_bytes % eb == 0:
                    return (width, width, *raw[:-1], int(row_bytes // eb))
            return (width, width, *raw)
        typed_in, typed_out = _typed_input_shape(node), _typed_output_shape(node)
        if (len(typed_in) == _MATRIX_2D_RANK and len(typed_out) == _MATRIX_2D_RANK and typed_in != typed_out and (
                (typed_in[0] == width * typed_out[0] and typed_out[1] == width * typed_in[1])
                or (typed_out[0] == width * typed_in[0] and typed_in[1] == width * typed_out[1]))):
            return (max(typed_in[0], typed_out[0]), max(typed_in[1], typed_out[1]))
        if node.sharding.local_tp_applied.value_or(False) and len(raw) == _MATRIX_2D_RANK:
            part = node.sharding.local_tp_partition.value if node.sharding.local_tp_partition.present else ""
            linear_role = domain_id_text(node.execution.lowering.linear_role)
            if part in {"group_pair_a", "row"} or (not part and linear_role in _LOCAL_TP_ROW_ROLES):
                return (raw[0], width * raw[1])
            return (width * raw[0], raw[1])
    if raw:
        return raw
    typed_out = _typed_port_shape(node.ports.tensor_outputs, node.ports.output_layout, node.ports.output_shape)
    return typed_out if typed_out else _typed_input_shape(node)


def _is_column_allgather_node(node: LogicalOpNode) -> bool:
    axis = _collective_axis(node).strip().lower()
    if axis == "dcp_tp" or (
        node.execution.token_work.vocab_size.present
        or domain_id_text(node.execution.lowering.linear_role) in _LOGITS_LINEAR_ROLES
        or node.ports.primary_output == Slot.of(_LOGITS_PORT)
        or (node.ports.tensor_outputs and node.ports.tensor_outputs[0].port == _LOGITS_PORT)
    ):
        return True
    return (
        node.role == "draft" and node.layer_idx < 0 and axis == "tp"
        and node.sharding.comm_group_size.present and not node.ports.output_layout.present
    )


def _resolve_allgather_shard_dim_logical(node: LogicalOpNode, shape: tuple[int, ...]) -> int | None:
    """Resolve the tensor coordinate gathered by an AllGather SSA node."""
    ndim = len(shape)
    if ndim == 0:
        return None
    in_s, out_s = _typed_input_shape(node), _typed_output_shape(node)
    if not out_s:
        out_s = shape
    if len(in_s) == len(out_s) == ndim:
        grown = [idx for idx in range(ndim) if out_s[idx] > in_s[idx]]
        if len(grown) == 1:
            return grown[0]
    return 1 if (ndim >= _MATRIX_2D_RANK and _is_column_allgather_node(node)) else 0


def _group_sharding(node: LogicalOpNode, parallel: ParallelSpec) -> OpShardingContract:
    """Constrain the CP factors to the collective's declared sub-axis."""
    sharding, axis, width = node.sharding, _collective_axis(node).strip().lower(), node.sharding.comm_group_size.value_or(0)
    if axis == "dcp_tp":
        return replace(sharding, tp=Slot.of(sharding.tp.value_or(width if width else parallel.dcp_tp_gather)), pcp=Slot.of(1), dp=Slot.of(1))
    if axis == "dcp_pcp":
        return replace(sharding, tp=Slot.of(1), pcp=Slot.of(sharding.pcp.value_or(width if width else parallel.dcp_pcp_factor)), dp=Slot.of(1))
    if axis == "dcp_dp":
        return replace(sharding, tp=Slot.of(1), pcp=Slot.of(1), dp=Slot.of(sharding.dp.value_or(width if width else parallel.dcp_dp_width)))
    if axis == "dcp_a2a":
        return replace(sharding, tp=Slot.of(sharding.tp.value_or(parallel.dcp_tp_gather)), pcp=Slot.of(1), dp=Slot.of(sharding.dp.value_or(parallel.dcp_dp_width)))
    return sharding


def _collective_group_options(sharding: OpShardingContract) -> dict[str, JsonValue]:
    return {
        key: slot.value
        for key, slot in (
            ("dcp_tp_gather", sharding.tp), ("dcp_pcp_factor", sharding.pcp),
            ("dcp_dp_width", sharding.dp), ("comm_group_size", sharding.comm_group_size),
            ("local_tp_width", sharding.local_tp_width), ("local_tp_stride", sharding.local_tp_stride),
        )
        if slot.present
    }


def _resolve_ep_source_rank(node: LogicalOpNode, source_rank: int | None) -> int:
    if source_rank is not None:
        return max(0, source_rank)
    return max(0, node.sharding.ep_rank.value_or(node.execution.moe.peer_rank.value_or(_transport(node).representative_rank.value_or(0))))


def _collective_axis(node: LogicalOpNode, *, default: str = "") -> str:
    if node.sharding.group_axis.present:
        return node.sharding.group_axis.value.value
    return node.sharding.comm_axis.value.value if node.sharding.comm_axis.present else default


def _parse_declared_group_ranks(node: LogicalOpNode) -> tuple[int, ...]:
    raw = node.sharding.group_ranks if node.sharding.group_ranks else _collective_execution(node).explicit_group_ranks.value_or(())
    if any(type(r) is not int or r < 0 for r in raw):
        raise ModelingError(f"collective_group_ranks_invalid:{raw}")
    ranks = tuple(raw)
    if len(set(ranks)) != len(ranks):
        raise ModelingError(f"collective_group_ranks_duplicate:{ranks}")
    return ranks


def resolve_op_comm_group_spec_logical(node: LogicalOpNode, parallel: ParallelSpec) -> tuple[MeshAxisName, int]:
    """Resolve canonical ``(group_axis, group_size)`` for one collective/transport SSA node."""
    fam = _node_family(node)
    raw_axis = _collective_axis(node, default="tp" if fam == "tp_allreduce" else "")
    if fam == "pp_p2p" or raw_axis.strip().lower() == "pp":
        return "pp", _PAIR_LEN
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, parallel, node.sharding)
    declared_ranks = _parse_declared_group_ranks(node)
    return mesh_axis, (len(declared_ranks) if len(declared_ranks) > 1 else width)


def resolve_transport_rank_groups_logical(
    topology: Topology, node: LogicalOpNode, replica: int,
) -> tuple[tuple[int, ...], ...]:
    """Resolve ordered communicator ranks against the SSA node's placed stage."""
    stage, parallel = node.sharding.source_stage.value_or(node.stage), topology.parallel
    if not 0 <= replica < parallel.external_dp * parallel.dp or not 0 <= stage < parallel.pp:
        raise ModelingError(f"transport_placement_coordinate_invalid:{node.op_id}:r{replica}:s{stage}")
    local_ranks, axis = frozenset(topology.ranks(replica, stage)), _collective_axis(node, default="tp")
    groups: tuple[tuple[int, ...], ...]
    if _node_family(node) == "pp_p2p" or axis == "pp":
        groups = topology.pipeline_peer_groups(replica, stage, node.sharding.destination_stage.value_or(stage + 1))
    else:
        explicit = _parse_declared_group_ranks(node)
        group_sharding = _group_sharding(node, parallel)
        groups = (explicit,) if explicit else topology.groups(
            axis, replica, stage, sharding=group_sharding, metadata=_collective_group_options(group_sharding),
        )
        if explicit:
            base_rep = (replica // parallel.dp) * parallel.dp
            domain = {rank for rep in range(base_rep, base_rep + parallel.dp) for rank in topology.ranks(rep, stage)}
            if not set(explicit).issubset(domain):
                raise ModelingError(f"transport_group_outside_placement:{node.op_id}:{explicit}")
    if not groups or any(len(set(g)) != len(g) or local_ranks.isdisjoint(g) for g in groups):
        raise ModelingError(f"transport_group_membership_missing:{node.op_id}:r{replica}:s{stage}")
    return groups


def _require_port_dtype(value: str | None, error: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(error)
    return value.strip().lower()

ScopeKind = _Scope
COLLECTIVE_FAMILIES = _COLLECTIVE_FAMILIES
EP_EXCHANGE_FAMILIES = _EP_EXCHANGE_FAMILIES
STATISTICAL_TRAFFIC_MODELS = _STATISTICAL_TRAFFIC_MODELS
REALIZED_ROUTING_BASES = _REALIZED_ROUTING_BASES
COMPOSITE_MX_QUANT_FORMATS = _COMPOSITE_MX_QUANT_FORMATS
COMPOSITE_MX_PAYLOAD_BYTES = _COMPOSITE_MX_PAYLOAD_BYTES
SCALE_PORT_NAMES = _SCALE_PORT_NAMES
MX_BLOCK_GROUP = _MX_BLOCK_GROUP
VALID_QUANT_PAYLOAD_BITS = _VALID_QUANT_PAYLOAD_BITS
VALID_QUANT_SCALE_BITS = _VALID_QUANT_SCALE_BITS
BITS_PER_BYTE = _BITS_PER_BYTE
FP4_BITS = _FP4_BITS
FP16_BITS = _FP16_BITS
FP32_BITS = _FP32_BITS
CEIL_EPS = _CEIL_EPS
INT_ROW_TOL = _INT_ROW_TOL
MATRIX_2D_RANK = _MATRIX_2D_RANK
GEMM_SHAPE_RANK = _GEMM_SHAPE_RANK
PAIR_LEN = _PAIR_LEN
FRACTAL_NZ_M0 = _FRACTAL_NZ_M0
FRACTAL_NZ_C0_BY_BITS = _FRACTAL_NZ_C0_BY_BITS
MAX_EXPLICIT_STRIDE_ROWS = _MAX_EXPLICIT_STRIDE_ROWS
DEFAULT_LAYOUT_STRIDED = _DEFAULT_LAYOUT_STRIDED
DEFAULT_PORT_OUT = _DEFAULT_PORT_OUT
DEFAULT_PORT_OUTPUT = _DEFAULT_PORT_OUTPUT
LOCAL_TP_ROW_ROLES = _LOCAL_TP_ROW_ROLES
LOGITS_LINEAR_ROLES = _LOGITS_LINEAR_ROLES
LOGITS_PORT = _LOGITS_PORT
SIBLING_PROJECTION_FAMILIES = _SIBLING_PROJECTION_FAMILIES
PACKED_SIBLING_FAMILIES = _PACKED_SIBLING_FAMILIES
DRAFT_SCOPES = _DRAFT_SCOPES
VISION_FAMILIES = _VISION_FAMILIES
is_mesh_axis_name = _is_mesh_axis_name
field_int = _field_int
node_family = _node_family
node_transport = _transport
collective_execution = _collective_execution
expansion_mode = _expansion_mode
node_scope = _node_scope
resolve_mesh_axis_and_width = _resolve_mesh_axis_and_width
node_declared_wire_bytes = _node_declared_wire_bytes
is_collective_node = _is_collective_node
payload_elem_bytes = _payload_elem_bytes
scale_dtype_text = _scale_dtype_text
layout_wire_shape = _layout_wire_shape
geometry_shape = _geometry_shape
primary_tensor_port = _primary_tensor_port
paired_scale_port = _paired_scale_port
typed_port_shape = _typed_port_shape
typed_input_shape = _typed_input_shape
typed_output_shape = _typed_output_shape
node_raw_shape = _node_raw_shape
explicit_matrix_shape = _explicit_matrix_shape
node_primary_dtype_text = _node_primary_dtype_text
resolve_collective_dtype_token = _resolve_collective_dtype_token
resolve_collective_elem_bytes = _resolve_collective_elem_bytes
resolve_collective_shape_logical = _resolve_collective_shape_logical
is_column_allgather_node = _is_column_allgather_node
resolve_allgather_shard_dim_logical = _resolve_allgather_shard_dim_logical
group_sharding = _group_sharding
collective_group_options = _collective_group_options
resolve_ep_source_rank = _resolve_ep_source_rank
collective_axis = _collective_axis
parse_declared_group_ranks = _parse_declared_group_ranks
require_port_dtype = _require_port_dtype
