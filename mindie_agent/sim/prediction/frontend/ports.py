# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed tensor, state, and event ports plus single-source semantic region projection.

[Role] Attach boundary ports, service triggers, reshard/transport projections,
  contraction operand bindings, and single-source ``SemanticRegion`` pointers
  natively on pure SSA ``LogicalOpNode`` graphs without recomputing FLOPs or bytes.
[Invariants] All logic runs exclusively on pure SSA ``LogicalOpNode`` graphs
  (zero parallel legacy shapes, zero precomputed scalars, zero ``.recipe``
  dispatch).
[Timeouts & Locks] Finite scans of the current graph. No locks or I/O.
[Side-Effect Policy] Creates immutable program, port, and region records.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    NotRequired,
    SupportsIndex,
    SupportsInt,
    TypedDict,
    TypeGuard,
    TypeVar,
)

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.catalog.projection_roles import linear_parameter_metadata
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    OpFamilyId,
    PortName,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import ParameterSelectorId
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_SHARDING_CONTRACT,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PeerTrafficRow,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import OperandLayoutKind, parse_operand_layout_kind
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.features import _TRIGGERS, SERVICE_FAMILIES
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.results import _TransportRecord as _TransportRecord
from mindie_agent.sim.prediction.results import _TransportValue as _TransportValue
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype, dtype_bytes
from mindie_agent.sim.schema.json_wire import _array, _mapping
from mindie_agent.sim.schema.parallel import (
    MESH_AXES,
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.stack import CacheStateABI, RuntimeQuantPlan
from mindie_agent.sim.schema.subgraphs import (
    EventPortSpec,
    PortSet,
    SemanticRegion,
    SemanticRegionKind,
    StatePortSpec,
    StateSlotKind,
    StateSlotRef,
    TensorPortSpec,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.types import MeshAxisName
    from mindie_agent.sim.ir import RuntimeEnvSemantics
    from mindie_agent.sim.ir.linear_sharding import CollectiveKind
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup,
        BandCollectivePlan,
    )
    from mindie_agent.sim.prediction.collectives.protocol import LoweredCollective
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.schema.hardware import Hardware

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
_KNOWN_STRIDED_LAYOUTS = frozenset({
    "", "strided", "nd", "bf16", "fp16", "fp32", "int8", "uint8",
    "fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_e5m2", "float16", "bfloat16", "float32",
})
_KNOWN_PACKED_SUBBYTE_LAYOUTS = frozenset({
    "int4", "fp4", "fp4_e2m1", "w4a8", "mxfp4", "mx_fp4", "mxfp4_e2m1",
    "mxfp8", "mx_fp8", "mxfp8_e4m3", "packed_subbyte",
})
_KNOWN_NZ_LAYOUT_PREFIXES = ("nz", "fractal_nz", "fractal")
_SPEC_CONTROL_FAMILIES = frozenset({"acceptance", "token_commit", "recover_ssm"})
_SPEC_COMMIT_STAGES = frozenset({"commit_intent", "commit", "state_publish", "plan", "conv_compact"})
_MOE_SIGNAL_FAMILIES = frozenset({"router", "topk", "routing", "grouped_gemm", "moe", "moe_init_routing", "mc2_protocol"})
_FUSED_MOE_MATRIX_VARIANTS = frozenset({"grouped_swiglu_quant", "dequant_swiglu_quant", "dual_batch_moe"})
_LINEAR_ATTN_FAMILIES = frozenset({
    "gdn", "gdn_gating", "gdn_output", "gdn_prepare", "gdn_state", "kda", "causal_conv",
    "causal_conv1d", "causal_conv1d_fn", "short_convolution", "conv_state_copy",
    "recurrent_local", "recurrent_output", "recurrent_scan", "recurrent_vector",
    "triangular_solve", "norm_gate", "state_gather", "state_scatter", "state_transfer",
})
_LATENT_ATTN_FAMILIES = frozenset({
    "mla", "dsa", "indexer", "lightning_indexer", "pooled_indexer",
    "index_pool", "index_projection", "indexer_slot_manage", "key_pool",
})
_SOFTMAX_ATTN_FAMILIES = frozenset({
    "attention", "compressed_attention", "attention_qk", "attention_pv", "attention_softmax",
    "attention_merge", "attention_metadata", "rotary", "cache_store", "cache_load",
    "cache_transfer", "kv_cache_write", "kv_offload_d2h", "kv_offload_h2d",
    "dcp_logsumexp_attention_update", "qkv_preprocess",
})
_LINEAR_PROJ_FAMILIES = frozenset({
    "qkv_projection", "gate_up_projection", "gate_projection", "o_projection",
    "output_projection", "down_projection", "projection", "gemm", "mxfp4_weight_supply",
})
_NORM_RESIDUAL_FAMILIES = frozenset({"rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant", "mhc", "attn_res_prefix"})
_ENGRAM_STATE_ROLES = frozenset({"engram_table", "ple_conv_state"})
_INDEX_STATE_ROLES = frozenset({"index_k", "index_scale", "index_tail"})
_MLA_STATE_ROLES = frozenset({"mla_latent", "mla_rotary"})
_SWA_STATE_ROLES = frozenset({"window_kv", "compressed_kv"})
_KV_STATE_ROLES = frozenset({"kv_k", "kv_v", "kv_combined"})
_RECOVER_STATE_ROLES = frozenset({"recurrent_checkpoint", "replay_record"})
_SLOT_PREFERRED_REGIONS: Mapping[StateSlotKind, tuple[SemanticRegionKind, ...]] = MappingProxyType({
    "engram_ple_table": ("embedding_table", "norm_residual", "softmax_attention", "latent_attention", "linear_attention"),
    "standard_kv": ("softmax_attention", "latent_attention", "linear_projection"),
    "swa_window": ("softmax_attention", "latent_attention", "linear_projection"),
    "mla_latent_rope": ("latent_attention", "softmax_attention", "linear_projection"),
    "dsa_sparse_index": ("latent_attention", "softmax_attention", "linear_projection"),
    "linear_conv_recurrent": ("linear_attention", "softmax_attention", "linear_projection"),
    "recover_ssm_ring": ("speculative_control", "linear_attention", "softmax_attention"),
    "stateless_dit": ("dit_denoise", "softmax_attention", "linear_projection"),
})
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
    if (node.role == "draft" or node.op_id.startswith("draft")
            or (node.capture.present and node.capture.value.producer_scope in _DRAFT_SCOPES)):
        return "draft"
    fam = _node_family(node)
    if (node.op_id.startswith("media") or node.execution.lowering.structure_block == Slot.of("vision")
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
            if node.execution.memory.row_bytes.present:
                eb, row_bytes = _resolve_collective_elem_bytes(node), node.execution.memory.row_bytes.value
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


def _matrix_to_directed_edges(
    matrix: Sequence[Sequence[float]], *, group_ranks: tuple[int, ...] = (), scale: float = 1.0, transpose: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    size = len(matrix)
    if size < _PAIR_LEN or any(len(row) != size for row in matrix):
        return ()
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    edges: list[tuple[int, int, int]] = []
    for s_idx in range(size):
        for d_idx in range(size):
            if s_idx == d_idx:
                continue
            raw_val = matrix[d_idx][s_idx] if transpose else matrix[s_idx][d_idx]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            val = float(raw_val) * float(scale)
            if val > 0.0 and (nbytes := int(math.ceil(val - _CEIL_EPS))) > 0 and ranks[s_idx] != ranks[d_idx]:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


_UNIFORM_PEER_EDGES_CACHE_LIMIT = 64


@_bounded_lru_cache(maxsize=_UNIFORM_PEER_EDGES_CACHE_LIMIT)
def _cached_uniform_peers_edges(
    vals: tuple[float, ...], direction: str, group_ranks: tuple[int, ...], storage_block_bytes: int,
) -> tuple[tuple[int, int, int], ...]:
    size = len(vals)
    if size < _PAIR_LEN or all(math.isclose(v, vals[0], rel_tol=_INT_ROW_TOL, abs_tol=_CEIL_EPS) for v in vals):
        return ()
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    denom = float(size - 1)
    per_rank_bytes = tuple(
        math.ceil((v / denom) / storage_block_bytes - _CEIL_EPS) * storage_block_bytes if v > 0.0 else 0
        for v in vals
    )
    if direction == "transpose":
        return tuple(
            (ranks[s_idx], ranks[d_idx], d_bytes)
            for s_idx in range(size)
            for d_idx, d_bytes in enumerate(per_rank_bytes)
            if s_idx != d_idx and d_bytes > 0 and ranks[s_idx] != ranks[d_idx]
        )
    return tuple(
        (ranks[s_idx], ranks[d_idx], s_bytes)
        for s_idx, s_bytes in enumerate(per_rank_bytes)
        if s_bytes > 0
        for d_idx in range(size)
        if s_idx != d_idx and ranks[s_idx] != ranks[d_idx]
    )


def _uniform_peers_to_directed_edges(
    traffic: PeerTraffic, *, group_ranks: tuple[int, ...] = (), storage_block_bytes: int = 1,
) -> tuple[tuple[int, int, int], ...]:
    return _cached_uniform_peers_edges(traffic.source_bytes, traffic.direction, group_ranks, storage_block_bytes)


def _peer_byte_matrix(traffic: PeerTraffic) -> tuple[tuple[float, ...], ...]:
    def source_rank(row: PeerTrafficRow) -> int:
        return row.source_rank

    return tuple(
        tuple(p + s for p, s in zip(row.payload_bytes, row.scale_bytes, strict=True))
        if row.scale_bytes and row.payload_bytes else (row.payload_bytes if row.payload_bytes else row.scale_bytes)
        for row in sorted(traffic.rows, key=source_rank)
    )


def _extract_directed_peer_edges(node: LogicalOpNode, *, group_ranks: tuple[int, ...] = ()) -> tuple[tuple[int, int, int], ...]:
    if not node.sharding.peer_traffic.present:
        return ()
    traffic = node.sharding.peer_traffic.value
    if traffic.rows:
        return _matrix_to_directed_edges(_peer_byte_matrix(traffic), group_ranks=group_ranks, transpose=traffic.direction == "transpose")
    if traffic.source_bytes:
        block_bytes, _ = dtype_bytes(_resolve_collective_dtype_token(node)).as_integer_ratio()
        return _uniform_peers_to_directed_edges(traffic, group_ranks=group_ranks, storage_block_bytes=block_bytes)
    return tuple(
        (src, dst, math.ceil(cell.payload_bytes - _CEIL_EPS))
        for cell in traffic.cells
        for src, dst in (((cell.source, cell.destination) if traffic.direction == "forward" else (cell.destination, cell.source)),)
        if src != dst and cell.payload_bytes > _CEIL_EPS
    )


_ENRICHED_RESHARD_CACHE_LIMIT = 64


@_bounded_lru_cache(maxsize=_ENRICHED_RESHARD_CACHE_LIMIT)
def _cached_enriched_reshard_action(
    action: ReshardAction,
    eff_kind: CollectiveKind,
    group_ranks: tuple[int, ...],
    edges_key: IdentityKey[tuple[tuple[int, int, int], ...]],
    src_stg: int | None,
    dst_stg: int | None,
) -> ReshardAction:
    return replace(
        action, kind=eff_kind, group_ranks=group_ranks, directed_peer_bytes=edges_key.value,
        source_stage=Slot.of(src_stg) if src_stg is not None else EMPTY_SLOT,
        destination_stage=Slot.of(dst_stg) if dst_stg is not None else EMPTY_SLOT,
    )


def _enrich_reshard_action(
    action: ReshardAction, node: LogicalOpNode, *, source_stage: int | None = None, destination_stage: int | None = None,
) -> ReshardAction:
    group_ranks = action.group_ranks if action.group_ranks else _parse_declared_group_ranks(node)
    edges = action.directed_peer_bytes if action.directed_peer_bytes else _extract_directed_peer_edges(node, group_ranks=group_ranks)
    cur_src = action.source_stage.value if action.source_stage.present else None
    cur_dst = action.destination_stage.value if action.destination_stage.present else None
    src_stg = cur_src if action.source_stage.present else source_stage
    dst_stg = cur_dst if action.destination_stage.present else destination_stage
    raw_coll = node.sharding.collective.value if node.sharding.collective.present else ""
    eff_kind: CollectiveKind = (
        "alltoallv"
        if (edges and action.kind == "alltoall" and (_node_family(node) == "alltoallv" or raw_coll == "alltoallv"))
        else action.kind
    )
    if (eff_kind == action.kind and group_ranks == action.group_ranks and edges == action.directed_peer_bytes
            and src_stg == cur_src and dst_stg == cur_dst):
        return action
    if edges and not action.directed_peer_bytes:
        return _cached_enriched_reshard_action(
            action, eff_kind, group_ranks, IdentityKey(edges), src_stg, dst_stg,
        )
    return replace(
        action, kind=eff_kind, group_ranks=group_ranks, directed_peer_bytes=edges,
        source_stage=Slot.of(src_stg) if src_stg is not None else EMPTY_SLOT,
        destination_stage=Slot.of(dst_stg) if dst_stg is not None else EMPTY_SLOT,
    )


def _resolve_collective_quant_format(
    node: LogicalOpNode, shape: tuple[int, ...], payload_dtype: str,
) -> QuantFormatSpec | None:
    paired = _paired_scale_port(node, prefer_outputs=_node_family(node) == "allgather")
    if paired is not None and shape:
        payload_port, scale_port = paired
        ref_shape = _geometry_shape(payload_port) or shape
        scale_shape, ndim = _geometry_shape(scale_port), len(ref_shape)
        if ndim >= 1 and scale_shape:
            cols = ref_shape[-1]
            payload_bits = (
                _COMPOSITE_MX_QUANT_FORMATS[payload_dtype].payload_bits
                if payload_dtype in _COMPOSITE_MX_QUANT_FORMATS else _elem_bits_for_dtype(payload_dtype)
            )
            scale_dt = (
                scale_port.dtype.value if scale_port.dtype.present
                else (node.quant.scale_dtype.value if node.quant.scale_dtype.present else DTypeCode.FP8_E8M0)
            )
            scale_bits = _elem_bits_for_dtype(scale_dt.value)
            group_c: int | None = None
            pack = 1
            if len(scale_shape) == ndim - 1 and scale_shape == ref_shape[:-1]:
                group_c = 0
            elif len(scale_shape) >= ndim and scale_shape[:ndim - 1] == ref_shape[:-1]:
                tail = scale_shape[ndim - 1:]
                units = math.prod(tail)
                if units == 1:
                    group_c = 0
                elif cols > 0 and units > 0:
                    pack = tail[1] if (len(tail) == _PAIR_LEN and tail[1] > 1) else 1
                    cand = (
                        node.quant.scale_group.value if node.quant.scale_group.present
                        else (cols // units if cols % units == 0 else math.ceil(cols / units))
                    )
                    if cand > 0 and ((math.ceil(cols / cand) + pack - 1) // pack) * pack == units:
                        group_c = cand
            if group_c is not None and payload_bits in _VALID_QUANT_PAYLOAD_BITS and scale_bits in _VALID_QUANT_SCALE_BITS:
                return QuantFormatSpec(
                    format_id=payload_dtype, payload_bits=payload_bits, activation_bits=payload_bits,
                    scale_dtype=scale_dt, scale_elem_bits=scale_bits, group_shape=(1, group_c), scale_pack_multiple=pack,
                )
    return _COMPOSITE_MX_QUANT_FORMATS.get(payload_dtype)


def _routing_peer_counts(node: LogicalOpNode) -> tuple[tuple[tuple[int, ...], ...], int, str] | None:
    moe = node.execution.moe
    if moe.peer_counts.present:
        matrix, size = moe.peer_counts.value, len(moe.peer_counts.value)
        if size < 1 or any(len(row) != size or any(type(v) is not int or v < 0 for v in row) for row in matrix):
            raise ModelingError("moe_transport_peer_counts_must_be_nonnegative_square_matrix")
        if not 0 <= moe.peer_rank.value_or(-1) < size:
            raise ModelingError("moe_transport_peer_counts_require_valid_representative_rank")
        return matrix, moe.peer_rank.value, moe.peer_basis.text_or(moe.routing_basis.text_or(""))
    realization = moe.routing_realization
    if not realization.present or not realization.value.ordered_routes:
        return None
    size = realization.value.ep_world_size
    cells = [[0] * size for _ in range(size)]
    for route in realization.value.ordered_routes:
        cells[route.source_rank][route.destination_rank] += 1
    return tuple(tuple(row) for row in cells), _resolve_ep_source_rank(node, None), moe.routing_basis.text_or("explicit_token_routing_integer")


def _resolve_ep_width(node: LogicalOpNode, parallel: ParallelSpec) -> int:
    return max(1, _transport(node).moe_ep_size.value_or(node.sharding.comm_group_size.value_or(node.sharding.ep.value_or(parallel.ep))))


def _resolve_ep_payload_spec_logical(
    node: LogicalOpNode, *, shape: tuple[int, ...], is_combine: bool,
) -> tuple[float, int, float, int, int]:
    """Resolve payload element width, scale geometry, and framed row bytes on one SSA node."""
    quant, memory, route = node.quant, node.execution.memory, node.execution.moe.moe_route
    frame = route.value.row_bytes.value_or(0) if route.present else 0
    all_ports = (*node.ports.tensor_inputs, *node.ports.tensor_outputs)
    scale_only = all_ports[0] if all_ports and all(p.port.value in _SCALE_PORT_NAMES for p in all_ports) else None
    scale_op = (
        node.execution.moe.ffn_role == Slot.of("expert_scale_dispatch")
        or memory.payload_kind.text_or("") in {"block_scale", "row_scale"}
        or scale_only is not None
    )
    dtype = quant.combine_dtype if is_combine and quant.combine_dtype.present else quant.payload_dtype
    if scale_op and not dtype.present:
        dtype = quant.scale_dtype
    if scale_only is not None and scale_only.dtype.present:
        raw_dt = scale_only.dtype.value.value
    elif dtype.present:
        raw_dt = dtype.value.value
    elif quant.dispatch_dtype.present and not is_combine:
        raw_dt = quant.dispatch_dtype.value.value
    else:
        raw_dt = _node_primary_dtype_text(node)
    if scale_op:
        eff_shape = _geometry_shape(scale_only) if scale_only is not None else ()
        return float(dtype_bytes(raw_dt)), math.prod((eff_shape if eff_shape else shape)[1:]), 0.0, 0, frame
    paired = None if (is_combine or frame) else _paired_scale_port(node, prefer_outputs=True)
    if paired is not None:
        payload_port, scale_port = paired
        p_shape, s_shape = _geometry_shape(payload_port), _geometry_shape(scale_port)
        p_dt = payload_port.dtype.value.value if payload_port.dtype.present else raw_dt
        width = node.execution.token_work.row_elements.value_or(p_shape[-1] if p_shape else (shape[-1] if shape else 0))
        s_dt = _scale_dtype_text(quant, scale_port)
        return _payload_elem_bytes(p_dt), max(0, width), (float(dtype_bytes(s_dt)) if s_dt else 1.0), (math.prod(s_shape[1:]) if s_shape else 0), frame
    width = node.execution.token_work.row_elements.value_or(shape[-1] if shape else 0)
    if not is_combine and not frame and quant.activation_scale_shape.present and quant.activation_scale_shape.value:
        s_dt = _scale_dtype_text(quant)
        return _payload_elem_bytes(raw_dt), max(0, width), (float(dtype_bytes(s_dt)) if s_dt else 1.0), math.prod(quant.activation_scale_shape.value[1:]), frame
    raw_norm = raw_dt.strip().lower()
    if raw_norm in _COMPOSITE_MX_PAYLOAD_BYTES:
        return _COMPOSITE_MX_PAYLOAD_BYTES[raw_norm], max(0, width), 1.0, math.ceil(width / max(1, quant.scale_group.value_or(_MX_BLOCK_GROUP))), frame
    payload_bytes = float(dtype_bytes(raw_dt))
    row_bytes = memory.row_bytes.value_or(memory.payload_row_bytes.value_or(0.0))
    if not is_combine and not frame and row_bytes > payload_bytes * width and width > 0:
        scale_width = float(dtype_bytes(quant.scale_dtype.value.value)) if quant.scale_dtype.present else 1.0
        return payload_bytes, width, scale_width, round((row_bytes - payload_bytes * width) / scale_width), frame
    return payload_bytes, max(0, width), 0.0, 0, frame


_EpRouteEvidence = (
    tuple[Literal["zero"], tuple[()]]
    | tuple[Literal["none"], None]
    | tuple[Literal["uniform_source_bytes"], tuple[float]]
    | tuple[Literal["expected_bytes"], tuple[float, ...]]
    | tuple[Literal["exact_rows", "exact_bytes"], tuple[int, ...]]
)


def _uniform_peers_outgoing_evidence(
    traffic: PeerTraffic, *, source_rank: int, is_stat: bool, row_bytes: float,
) -> _EpRouteEvidence | None:
    vals = traffic.source_bytes
    if len(vals) < _PAIR_LEN:
        return None
    size, is_transpose = len(vals), traffic.direction == "transpose"
    eff_rank, denom = source_rank % size, float(size - 1)
    off_diag = tuple((vals[d] / denom) if is_transpose else (vals[eff_rank] / denom) for d in range(size) if d != eff_rank)
    if all(val <= 0.0 for val in off_diag):
        return "zero", ()
    if all(math.isclose(v, vals[0], rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL) for v in vals) and not is_stat:
        return "uniform_source_bytes", (vals[eff_rank],)
    if is_stat:
        return "expected_bytes", off_diag
    if row_bytes > 0.0 and all(math.isclose(v / row_bytes, float(round(v / row_bytes)), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
        return "exact_rows", tuple(int(round(v / row_bytes)) for v in off_diag if v > 0.0)
    if all(math.isclose(v, float(round(v)), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
        return "exact_bytes", tuple(int(round(v)) for v in off_diag if v > 0.0)
    return "expected_bytes", off_diag


def _extract_peer_route_evidence(
    node: LogicalOpNode, *, source_rank: int, is_combine: bool, row_bytes: float,
) -> _EpRouteEvidence:
    sharding, moe = node.sharding, node.execution.moe
    routing = _routing_peer_counts(node)
    counts = routing[0] if routing is not None else ()
    basis, model = moe.routing_basis.text_or("").strip().lower(), sharding.traffic_model.text_or("").strip().lower()
    is_stat = (
        basis in _STATISTICAL_TRAFFIC_MODELS or model in _STATISTICAL_TRAFFIC_MODELS
        or (sharding.ep_transport_mode.value_or(False) and not counts
            and basis not in _REALIZED_ROUTING_BASES and model not in _REALIZED_ROUTING_BASES)
    )
    if sharding.peer_traffic.present:
        traffic = sharding.peer_traffic.value
        if matrix := _peer_byte_matrix(traffic):
            size = len(matrix)
            if any(len(row) != size for row in matrix):
                raise ModelingError("moe_transport_peer_bytes_must_be_square_matrix")
            rank = source_rank % size
            off_diag = tuple(matrix[p][rank] if traffic.direction == "transpose" else matrix[rank][p] for p in range(size) if p != rank)
            if not any(v > 0.0 for v in off_diag):
                return "zero", ()
            if is_stat:
                return "expected_bytes", off_diag
            if row_bytes > 0.0 and all(math.isclose(v / row_bytes, round(v / row_bytes), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
                return "exact_rows", tuple(round(v / row_bytes) for v in off_diag if v > 0.0)
            return "exact_bytes", tuple(math.ceil(v - _CEIL_EPS) for v in off_diag if v > 0.0)
        if (uniform := _uniform_peers_outgoing_evidence(traffic, source_rank=source_rank, is_stat=is_stat, row_bytes=row_bytes)) is not None:
            return uniform
    if counts:
        rank = source_rank % len(counts)
        row = tuple(counts[p][rank] for p in range(len(counts))) if is_combine else counts[rank]
        outgoing = tuple(v for p, v in enumerate(row) if p != rank and v > 0)
        return ("exact_rows", outgoing) if outgoing else ("zero", ())
    return "none", None


def _reshard_from_active_uniform_bytes(
    src: TensorShardingSpec, dst: TensorShardingSpec, *, tensor_role: str, shape: tuple[int, ...],
    ep_width: int, target_dir_bytes: float, payload_eb: float, row_bytes: float, op_id: str,
) -> ReshardAction:
    uniform_rf = (ep_width - 1) / float(ep_width)
    if target_dir_bytes <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op_id)
    if row_bytes > 0.0 and uniform_rf > 0.0 and shape:
        active_rows_f = target_dir_bytes / (row_bytes * uniform_rf)
        active_rows_i = int(round(active_rows_f))
        if active_rows_i > 0 and math.isclose(active_rows_f, float(active_rows_i), rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL):
            active_shape = (active_rows_i, *shape[1:])
            a_src = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
            a_dst = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
            return derive_reshard(a_src, a_dst, elem_bytes=Slot.of(payload_eb), op_id=op_id)
    full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
    if full_bytes > 0.0 and 0.0 < (target_dir_bytes / full_bytes) < 1.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(target_dir_bytes / full_bytes), op_id=op_id)
    return ReshardAction("alltoall", "ep", ep_width, int(round(target_dir_bytes)), False, "ep_active_uniform_traffic", op_id=op_id)


def _pack_exact_peer_rows(
    src: TensorShardingSpec, dst: TensorShardingSpec, counts: tuple[int, ...], *,
    payload_eb: float, elems_per_row: int, scale_eb: float, scale_elems_per_row: int, framed_row_bytes: int, op_id: str,
) -> ReshardAction:
    if framed_row_bytes > 0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(tuple(c * framed_row_bytes for c in counts)), op_id=op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0:
        peer_bytes = tuple(
            derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), remote_slice_shape=Slot.of((c * elems_per_row,)), op_id=op_id).directional_bytes_per_rank
            + derive_reshard(src, dst, elem_bytes=Slot.of(scale_eb), remote_slice_shape=Slot.of((c * scale_elems_per_row,)), op_id=op_id).directional_bytes_per_rank
            for c in counts
        )
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(peer_bytes), op_id=op_id)
    return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), peer_slices=Slot.of(tuple(c * elems_per_row for c in counts)), op_id=op_id)


def _is_combine_ep_node(node: LogicalOpNode) -> bool:
    route, tr = node.execution.moe.moe_route, _transport(node)
    dispatch, mc2 = tr.moe_dispatch, tr.mc2_phase
    return (
        "moe_reverse_transport" in node.execution.fusion.semantic_effects
        or _node_family(node) in {"mc2_combine", "moe_combine"}
        or node.execution.moe.ffn_role == Slot.of("expert_combine")
        or (route.present and (route.value.route_reverse.value_or(False) or route.value.kind == Slot.of("combine")))
        or (mc2.present and (mc2.value.route_reverse.value_or(False) or mc2.value.kind == Slot.of("combine")))
        or (dispatch.present and dispatch.value.stage == "combine")
        or node.sharding.transpose_of_source_assignments.value_or(False)
        or node.sharding.reverse_of_collective.present
    )


def project_ep_exchange_action_logical(
    node: LogicalOpNode, parallel: ParallelSpec, *, source_rank: int = 0,
) -> ReshardAction:
    """[Cohesive-Pipeline] Single-source L3 publisher of exact per-occurrence EP ``ReshardAction``."""
    if isinstance(source_rank, bool) or not isinstance(source_rank, int) or source_rank < 0:
        raise ModelingError(f"ep_exchange_source_rank_invalid:{source_rank!r}")
    ep_width = _resolve_ep_width(node, parallel)
    if ep_width <= 1:
        return ReshardAction("none", "replicated", 1, 0, False, "ep_single_rank", op_id=node.op_id)
    shape = _node_raw_shape(node) or _typed_output_shape(node)
    is_combine = _is_combine_ep_node(node)
    payload_eb, elems_per_row, scale_eb, scale_elems_per_row, framed_row_bytes = _resolve_ep_payload_spec_logical(
        node, shape=shape, is_combine=is_combine,
    )
    row_bytes = node.execution.memory.row_bytes.value_or(node.execution.memory.payload_row_bytes.value_or(0.0))
    if row_bytes <= 0.0:
        row_bytes = float(framed_row_bytes) if framed_row_bytes > 0 else (float(elems_per_row) * payload_eb + float(scale_elems_per_row) * scale_eb)
    fam = _node_family(node)
    tensor_role, token_dim_slot = (fam if fam else "alltoall"), (Slot.of(0) if shape else EMPTY_SLOT)
    src = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=token_dim_slot),))
    dst = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=token_dim_slot),))
    evidence = _extract_peer_route_evidence(node, source_rank=source_rank, is_combine=is_combine, row_bytes=row_bytes)
    if evidence[0] == "zero":
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
    if evidence[0] == "uniform_source_bytes":
        src_b, uniform_rf_up = evidence[1][0], (ep_width - 1) / float(ep_width)
        if not (bool(shape) and row_bytes > 0.0 and math.isclose(float(shape[0]) * row_bytes * uniform_rf_up, src_b, rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL)):
            return _reshard_from_active_uniform_bytes(
                src, dst, tensor_role=tensor_role, shape=shape, ep_width=ep_width,
                target_dir_bytes=src_b, payload_eb=payload_eb, row_bytes=row_bytes, op_id=node.op_id,
            )
    if evidence[0] == "exact_rows":
        return _pack_exact_peer_rows(
            src, dst, evidence[1], payload_eb=payload_eb, elems_per_row=elems_per_row,
            scale_eb=scale_eb, scale_elems_per_row=scale_elems_per_row, framed_row_bytes=framed_row_bytes, op_id=node.op_id,
        )
    if evidence[0] == "exact_bytes":
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(evidence[1]), op_id=node.op_id)
    if evidence[0] == "expected_bytes":
        exp_total = max(0.0, math.fsum(evidence[1]))
        full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
        if exp_total <= 0.0:
            return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
        if full_bytes > 0.0 and 0.0 < (exp_total / full_bytes) < 1.0:
            return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(exp_total / full_bytes), op_id=node.op_id)
        return ReshardAction("alltoall", "ep", ep_width, int(exp_total), False, "ep_expected_traffic", op_id=node.op_id)

    declared_wire = _node_declared_wire_bytes(node)
    if declared_wire is not None and declared_wire <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
    uniform_rf, moe = (ep_width - 1) / float(ep_width), node.execution.moe
    source_rows = node.execution.token_work.source_rows.value_or(0.0)
    is_expected_only = (
        moe.routing_basis.text_or("").strip().lower() in _STATISTICAL_TRAFFIC_MODELS
        or node.sharding.traffic_model.text_or("").strip().lower() in _STATISTICAL_TRAFFIC_MODELS
        or node.sharding.ep_transport_mode.value_or(False) or node.sharding.ep_alltoall_overlap_branch.value_or(False)
        or not math.isclose(moe.eplb_peak_to_avg.value_or(1.0), 1.0, rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        or not math.isclose(source_rows, round(source_rows), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
    )
    if is_expected_only:
        full_bytes = float(shape[0]) * row_bytes if shape and row_bytes > 0.0 else 0.0
        eff_rf = declared_wire / full_bytes if (declared_wire is not None and 0.0 < declared_wire < full_bytes) else uniform_rf
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(eff_rf), op_id=node.op_id)
    if framed_row_bytes > 0 and shape:
        if shape[0] % ep_width == 0:
            per_peer = (shape[0] // ep_width) * framed_row_bytes
            return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of((per_peer,) * (ep_width - 1)), op_id=node.op_id)
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(uniform_rf), op_id=node.op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0 and shape:
        p_act = derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=node.op_id)
        s_shape = (shape[0], scale_elems_per_row)
        s_src = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
        s_dst = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
        s_act = derive_reshard(s_src, s_dst, elem_bytes=Slot.of(scale_eb), op_id=node.op_id)
        total_b = p_act.directional_bytes_per_rank + s_act.directional_bytes_per_rank
        if p_act.irreducible and s_act.irreducible:
            return derive_reshard(src, dst, elem_bytes=Slot.of(1), remote_slice_shape=Slot.of((total_b,)), op_id=node.op_id)
        return ReshardAction("alltoall", "ep", ep_width, total_b, False, "ep_alltoall_reshard", op_id=node.op_id)
    return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=node.op_id)


def _derive_wire_reshard(
    src: TensorShardingSpec, dst: TensorShardingSpec, *, node: LogicalOpNode, shape: tuple[int, ...],
    elem_bytes: float, declared_wire: float | None, quant_format: QuantFormatSpec | None = None,
    pp_delta: int = 0, src_stage: Slot[int] = EMPTY_SLOT, dst_stage: Slot[int] = EMPTY_SLOT,
) -> ReshardAction:
    if declared_wire is not None and declared_wire <= 0.0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta, remote_slice_shape=Slot.of((0,)),
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    if shape and math.prod(shape) > 0:
        if quant_format is not None:
            return derive_reshard(src, dst, quant_format=Slot.of(quant_format), op_id=node.op_id)
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta,
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    if declared_wire is not None and declared_wire > 0.0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(1), pp_stage_delta=pp_delta,
            remote_slice_shape=Slot.of((int(math.ceil(declared_wire - _CEIL_EPS)),)),
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    return derive_reshard(
        src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta, remote_slice_shape=Slot.of((0,)),
        op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
    )


def _reshard_for_collective_node_logical(
    node: LogicalOpNode, parallel: ParallelSpec, *, source_rank: int | None = None,
) -> ReshardAction | None:
    """Derive one per-occurrence ``ReshardAction`` natively from an SSA ``LogicalOpNode``."""
    fam, elem_bytes, declared_wire = _node_family(node), _resolve_collective_elem_bytes(node), _node_declared_wire_bytes(node)
    if fam == "pp_p2p":
        shape = _resolve_collective_shape_logical(node, _PAIR_LEN)
        src_stage = node.sharding.source_stage.value_or(node.stage)
        dest = node.sharding.destination_stage.value_or(src_stage + 1)
        spec = TensorShardingSpec(tensor_role=fam, logical_shape=shape, partitions=(AxisPartition("stage", "pp", 1),))
        action = _derive_wire_reshard(
            spec, spec, node=node, shape=shape, elem_bytes=elem_bytes, declared_wire=declared_wire,
            pp_delta=(dest - src_stage) if (dest - src_stage) else 1,
            src_stage=Slot.of(src_stage), dst_stage=Slot.of(dest),
        )
        return _enrich_reshard_action(action, node, source_stage=src_stage, destination_stage=dest)
    raw_axis = _collective_axis(node, default="tp" if fam == "tp_allreduce" else "")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, parallel, node.sharding)
    if width <= 1 or mesh_axis == "replicated":
        return None
    raw_coll = node.sharding.collective.value if node.sharding.collective.present else ""
    if mesh_axis == "ep" and (fam in _EP_EXCHANGE_FAMILIES or raw_coll in {"alltoall", "alltoallv"}):
        return _enrich_reshard_action(project_ep_exchange_action_logical(node, parallel, source_rank=_resolve_ep_source_rank(node, source_rank)), node)
    shape, declared_ranks = _resolve_collective_shape_logical(node, width), _parse_declared_group_ranks(node)
    if fam in {"allreduce", "tp_allreduce"}:
        src = TensorShardingSpec(fam, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("hidden", "replicated", 1),), declared_ranks)
    elif fam in {"reduce_scatter", "matmul_reduce_scatter"}:
        src = TensorShardingSpec(fam, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("seq", mesh_axis, width, dim=Slot.of(0) if shape else EMPTY_SLOT),), declared_ranks)
    elif fam in {"allgather", "allgather_matmul", "all_gather_matmul", "engram_broadcast"}:
        ag_dim = _resolve_allgather_shard_dim_logical(node, shape)
        ag_slot = Slot.of(ag_dim) if ag_dim is not None else EMPTY_SLOT
        src = TensorShardingSpec(fam, shape, (AxisPartition("shard", mesh_axis, width, dim=ag_slot),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("shard", "replicated", 1, dim=ag_slot),), declared_ranks)
    elif len(shape) >= _MATRIX_2D_RANK:
        src = TensorShardingSpec(fam, shape, (AxisPartition("dim0", mesh_axis, width, dim=Slot.of(0)),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("dim1", mesh_axis, width, dim=Slot.of(1)),), declared_ranks)
    else:
        src = TensorShardingSpec(fam, shape, (AxisPartition("src_shard", mesh_axis, width),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("dst_shard", mesh_axis, width),), declared_ranks)
    quant_format = (
        _resolve_collective_quant_format(node, shape, _resolve_collective_dtype_token(node))
        if (shape and math.prod(shape) > 0 and (declared_wire is None or declared_wire > 0.0)) else None
    )
    action = _derive_wire_reshard(
        src, dst, node=node, shape=shape, elem_bytes=elem_bytes, declared_wire=declared_wire, quant_format=quant_format,
    )
    return _enrich_reshard_action(action, node)


def project_rank_reshard_actions_logical(
    nodes: Sequence[LogicalOpNode], *, parallel: ParallelSpec, source_rank: int = 0,
) -> dict[str, ReshardAction]:
    """Project final rank-local per-occurrence ``ReshardAction``s keyed by ``op_id``."""
    actions: dict[str, ReshardAction] = {}
    for node in nodes:
        if _is_collective_node(node) and (action := _reshard_for_collective_node_logical(node, parallel, source_rank=source_rank)) is not None:
            actions[node.op_id] = action
    return actions


def _megamoe_phase_plans_logical(
    node: LogicalOpNode, topology: Topology, *, replica: int, stack: str,
) -> tuple[ReshardAction | None, BandCollectivePlan | None]:
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectivePlan,
        build_band_collective_plan_from_reshard,
    )

    # Fusion owns two independent EP exchanges. The final grouped GEMM has no
    # standalone MoeDispatchKernelSpec and must not collapse them into one cut.
    geometry = node.execution.moe.megamoe_geometry.value
    dtype = _node_primary_dtype_text(node)
    quant = node.quant
    dispatch_dtype = quant.dispatch_dtype.text_or(
        quant.input_format.text_or(dtype) if geometry.base.effective_enable_fused_mc2 == Slot.of(1)
        else quant.compute_format.text_or(dtype)
    )
    combine_dtype = quant.combine_dtype.text_or(quant.comm_dtype.text_or(dtype))
    volumes = (
        ("dispatch", geometry.dispatch_link_bytes, dispatch_dtype, geometry.dispatch_traffic),
        ("combine", geometry.combine_link_bytes, combine_dtype, geometry.combine_traffic),
    )
    mesh_axis, width = _resolve_mesh_axis_and_width(_collective_axis(node, default="ep"), topology.parallel, node.sharding)
    if width <= 1:
        return None, None
    src_stage, ranks = node.sharding.source_stage.value_or(node.stage), _parse_declared_group_ranks(node)
    groups_all: list[BandCollectiveGroup] = []
    total_dir_bytes = 0
    for label, volume, dtype, traffic in volumes:
        phase_node = replace(node, sharding=replace(node.sharding, peer_traffic=traffic))
        edges = _extract_directed_peer_edges(phase_node, group_ranks=ranks)
        if volume <= 0.0 and not edges:
            continue
        dir_bytes = math.ceil(volume - _CEIL_EPS) if volume > 0.0 else 0
        total_dir_bytes += dir_bytes
        action = ReshardAction(
            "alltoallv" if edges else "alltoall", mesh_axis, width, dir_bytes, dir_bytes > 0 or bool(edges),
            f"megamoe_{label}", op_id=f"{node.op_id}:{label}", group_ranks=ranks, directed_peer_bytes=edges,
        )
        if (plan := build_band_collective_plan_from_reshard(
            topology, action, replica=replica, stage=src_stage, stack=stack,
            expansion_mode=_expansion_mode(node), dtype=dtype if dtype else None,
        )) is not None:
            groups_all.extend(plan.groups)
    combined = ReshardAction("alltoall", mesh_axis, width, total_dir_bytes, total_dir_bytes > 0, "megamoe_dispatch_combine", op_id=node.op_id, group_ranks=ranks)
    if not groups_all:
        return combined, None
    return combined, BandCollectivePlan(
        family="alltoall", groups=tuple(groups_all), topology=topology,
        group_axis=mesh_axis, group_size=max(len(g.ranks) for g in groups_all),
    )


_TRANSPORT_SCALAR_TYPES = frozenset({type(None), bool, int, float, str})


def _is_transport_value(value: _Value, seen: set[int] | None = None) -> TypeGuard[_TransportValue]:
    scalars = _TRANSPORT_SCALAR_TYPES
    if type(value) in scalars:
        return True
    if isinstance(value, dict) and _mapping(value):
        vid = id(value)
        if seen is not None and vid in seen:
            return True
        for v in value.values():
            if type(v) not in scalars and not _is_transport_value(v, seen):
                return False
        if seen is not None:
            seen.add(vid)
        return True
    if _array(value):
        vid = id(value)
        if seen is not None and vid in seen:
            return True
        for item in value:
            if type(item) not in scalars and not _is_transport_value(item, seen):
                return False
        if seen is not None:
            seen.add(vid)
        return True
    return isinstance(value, (bool, int, float, str))


def _is_transport_record(
    record: dict[str, _Value], *, validated_ids: set[int] | None = None,
) -> TypeGuard[_TransportRecord]:
    scalars = _TRANSPORT_SCALAR_TYPES
    for value in record.values():
        if type(value) not in scalars and not _is_transport_value(value, validated_ids):
            return False
    return True


def _transport_record(
    record: dict[str, _Value], *, validated_ids: set[int] | None = None,
) -> _TransportRecord:
    if _is_transport_record(record, validated_ids=validated_ids):
        return record
    raise ModelingError("transport_projection_record_invalid")


def _is_receipt_groups(value: _TransportValue) -> TypeGuard[Sequence[Sequence[int]]]:
    return _array(value) and all(_array(group) and all(isinstance(rank, int) for rank in group) for group in value)


def _receipt_for_replica(receipt: _TransportRecord, replica: int) -> _TransportRecord:
    from mindie_agent.sim.prediction.collectives.protocol import _build_receipt_invocation_id

    op_id, stage, group_axis = receipt["op_id"], receipt["stage"], receipt["group_axis"]
    collective, communicator_id, coset_id, groups = receipt["collective"], receipt["communicator_id"], receipt["coset_id"], receipt["groups"]
    if not (isinstance(op_id, str) and isinstance(stage, int) and isinstance(group_axis, str)
            and isinstance(collective, str) and isinstance(communicator_id, str)
            and isinstance(coset_id, str) and _is_receipt_groups(groups)):
        raise ModelingError("transport_projection_receipt_identity_invalid")
    invocation_id = _build_receipt_invocation_id(
        op_id=op_id, replica=replica, stage=stage, group_axis=group_axis, collective=collective,
        communicator_id=communicator_id, coset_id=coset_id, groups=groups,
    )
    return {**receipt, "replica": int(replica), "invocation_id": invocation_id}


class DirectedTransportProjection(TypedDict):
    op_id: str
    family: str
    replica: int
    stage: int
    group_axis: str
    group_size: int
    reshard: ReshardAction | None
    plan: BandCollectivePlan | None
    lowered: tuple[LoweredCollective, ...]
    obligations: _TransportRecord | None
    receipt: _TransportRecord | None


_GLOBAL_EP_GROUPS_CACHE_LIMIT = 8


@dataclass(frozen=True, slots=True)
class _EpTopologySnapshot:
    machine: Hardware
    parallel: ParallelSpec
    namespace: str
    collective_startup_mode: str
    runtime_env: RuntimeEnvSemantics | None
    has_primitive_table: bool
    p18_startup_us: float
    p18_eager_startup_us: float
    p18_link_bytes_per_ms: float
    p18_single_peer_cap_bytes_per_ms: float
    p18_single_peer_cap_scopes: frozenset[str]
    p18_measured_scope: str
    p18_measured_collective: str
    p18_measured_world_size: int
    p15_aiv_first_issue_us: float
    p15_issue_interval_us: float
    p15_host_submit_us: float
    p16_stream_event_us: float
    p17_eager_sync_us: float
    p20_pinned_d2h_startup_us: float
    p19_duplex_blocked_us: float
    p19_duplex_eager_us: float
    p19_duplex_bytes_per_ms: float
    p19_uncoalesced_duplex: bool
    vector_invocation_us: float

    def rebuild_topology(self) -> Topology:
        from mindie_agent.sim.prediction.collectives.topology import Topology as _ConcreteTopology

        rebuilt = _ConcreteTopology(
            self.machine,
            self.parallel,
            self.namespace,
            collective_startup_mode=self.collective_startup_mode,
            runtime_env=self.runtime_env,
        )
        rebuilt._has_primitive_table = self.has_primitive_table
        rebuilt.p18_startup_us = self.p18_startup_us
        rebuilt.p18_eager_startup_us = self.p18_eager_startup_us
        rebuilt._p18_link_bytes_per_ms = self.p18_link_bytes_per_ms
        rebuilt._p18_single_peer_cap_bytes_per_ms = self.p18_single_peer_cap_bytes_per_ms
        rebuilt._p18_single_peer_cap_scopes = self.p18_single_peer_cap_scopes
        rebuilt._p18_measured_scope = self.p18_measured_scope
        rebuilt._p18_measured_collective = self.p18_measured_collective
        rebuilt._p18_measured_world_size = self.p18_measured_world_size
        rebuilt._p15_aiv_first_issue_us = self.p15_aiv_first_issue_us
        rebuilt._p15_issue_interval_us = self.p15_issue_interval_us
        rebuilt._p15_host_submit_us = self.p15_host_submit_us
        rebuilt._p16_stream_event_us = self.p16_stream_event_us
        rebuilt._p17_eager_sync_us = self.p17_eager_sync_us
        rebuilt._p20_pinned_d2h_startup_us = self.p20_pinned_d2h_startup_us
        rebuilt._p19_duplex_blocked_us = self.p19_duplex_blocked_us
        rebuilt._p19_duplex_eager_us = self.p19_duplex_eager_us
        rebuilt._p19_duplex_bytes_per_ms = self.p19_duplex_bytes_per_ms
        rebuilt._p19_uncoalesced_duplex = self.p19_uncoalesced_duplex
        rebuilt._vector_invocation_us = self.vector_invocation_us
        return rebuilt


@dataclass(frozen=True, slots=True)
class _EpExplicitActionSpec:
    kind: CollectiveKind
    axis: MeshAxisName
    group_width: int
    op_id: str
    group_ranks: tuple[int, ...]
    directed_peer_bytes: tuple[tuple[int, int, int], ...]
    peer_matrix_bytes: tuple[tuple[int, ...], ...]
    local_copy_bytes: tuple[int, ...]
    transport_rail_id: Slot[int | str]
    source_stage: Slot[int]
    destination_stage: Slot[int]

    def to_reshard_action(self) -> ReshardAction:
        return ReshardAction(
            kind=self.kind,
            axis=self.axis,
            group_width=self.group_width,
            directional_bytes_per_rank=0,
            irreducible=True,
            reason="explicit_edges",
            op_id=self.op_id,
            group_ranks=self.group_ranks,
            directed_peer_bytes=self.directed_peer_bytes,
            source_stage=self.source_stage,
            destination_stage=self.destination_stage,
            transport_rail_id=self.transport_rail_id,
            local_copy_bytes=self.local_copy_bytes,
            peer_matrix_bytes=self.peer_matrix_bytes,
        )


def _topology_ep_snapshot(topology: Topology) -> _EpTopologySnapshot | None:
    from mindie_agent.sim.prediction.collectives.topology import Topology as _ConcreteTopology

    if type(topology) is not _ConcreteTopology or topology._transport_bindings:
        return None
    machine = topology.machine
    if (
        len(topology.collective_protocols) != len(machine.collective_protocols)
        or any(topology.collective_protocols.get(k) != v for k, v in machine.collective_protocols)
        or len(topology.links) != len(machine.links)
        or any(topology.links.get(lk.name) != lk for lk in machine.links)
    ):
        return None
    return _EpTopologySnapshot(
        machine=machine,
        parallel=topology.parallel,
        namespace=topology.namespace,
        collective_startup_mode=topology.collective_startup_mode,
        runtime_env=topology.runtime_env,
        has_primitive_table=topology._has_primitive_table,
        p18_startup_us=topology.p18_startup_us,
        p18_eager_startup_us=topology.p18_eager_startup_us,
        p18_link_bytes_per_ms=topology._p18_link_bytes_per_ms,
        p18_single_peer_cap_bytes_per_ms=topology._p18_single_peer_cap_bytes_per_ms,
        p18_single_peer_cap_scopes=topology._p18_single_peer_cap_scopes,
        p18_measured_scope=topology._p18_measured_scope,
        p18_measured_collective=topology._p18_measured_collective,
        p18_measured_world_size=topology._p18_measured_world_size,
        p15_aiv_first_issue_us=topology._p15_aiv_first_issue_us,
        p15_issue_interval_us=topology._p15_issue_interval_us,
        p15_host_submit_us=topology._p15_host_submit_us,
        p16_stream_event_us=topology._p16_stream_event_us,
        p17_eager_sync_us=topology._p17_eager_sync_us,
        p20_pinned_d2h_startup_us=topology._p20_pinned_d2h_startup_us,
        p19_duplex_blocked_us=topology._p19_duplex_blocked_us,
        p19_duplex_eager_us=topology._p19_duplex_eager_us,
        p19_duplex_bytes_per_ms=topology._p19_duplex_bytes_per_ms,
        p19_uncoalesced_duplex=topology._p19_uncoalesced_duplex,
        vector_invocation_us=topology._vector_invocation_us,
    )


def _ep_plan_action_key(action: ReshardAction) -> _EpExplicitActionSpec | ReshardAction:
    edges = action.directed_peer_bytes
    if (
        edges
        and action.kind not in {"none", "local_slice", "p2p"}
        and edges[0][0] != edges[0][1]
        and edges[0][2] > 0
    ):
        return _EpExplicitActionSpec(
            kind=action.kind,
            axis=action.axis,
            group_width=action.group_width,
            op_id=action.op_id,
            group_ranks=action.group_ranks,
            directed_peer_bytes=edges,
            peer_matrix_bytes=action.peer_matrix_bytes,
            local_copy_bytes=action.local_copy_bytes,
            transport_rail_id=action.transport_rail_id,
            source_stage=action.source_stage,
            destination_stage=action.destination_stage,
        )
    return action


@_bounded_lru_cache(maxsize=_GLOBAL_EP_GROUPS_CACHE_LIMIT)
def _cached_ep_band_groups(
    topo_snapshot: _EpTopologySnapshot,
    target_groups: tuple[tuple[int, ...], ...],
    action_spec: _EpExplicitActionSpec | ReshardAction,
    stack: str,
    eff_dtype: str | None,
    expansion_mode: str | None,
    resolved_algo: str | None,
) -> tuple[str, tuple[BandCollectiveGroup, ...], str, int] | None:
    if not target_groups:
        return None
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup as _BandCollectiveGroup,
    )
    from mindie_agent.sim.prediction.collectives.protocol import lower_reshard_action

    action = action_spec.to_reshard_action() if isinstance(action_spec, _EpExplicitActionSpec) else action_spec
    rebuilt = topo_snapshot.rebuild_topology()
    lowered_list = tuple(
        lower_reshard_action(
            action, grp, rebuilt,
            stack=stack, expansion_mode=expansion_mode, dtype=eff_dtype,
            communicator_id=action.op_id, coset_id=f"g{idx}",
            collective_algorithm=resolved_algo,
        )
        for idx, grp in enumerate(target_groups)
    )
    groups = tuple(_BandCollectiveGroup(ranks=item.group, lowered=item) for item in lowered_list)
    return (
        str(lowered_list[0].collective),
        groups,
        action.axis,
        max((len(item.group) for item in lowered_list), default=0),
    )


def project_directed_transport_obligations_logical(
    nodes: Sequence[LogicalOpNode], *, topology: Topology, replica: int = 0, source_rank: int | None = None,
    stack: str = "default", scope_to_replica: bool = False, bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> dict[str, DirectedTransportProjection]:
    """Project forward directed pair/port/die/switch transport obligations for collective SSA nodes."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectivePlan as _BandCollectivePlan,
    )
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan_from_reshard,
        publish_evaluated_transport_receipt,
    )

    out: dict[str, DirectedTransportProjection] = {}
    if bound_plan is not None and len(nodes) != 1:
        raise ModelingError("bound_transport_plan_requires_one_occurrence")
    parallel = topology.parallel
    for node in nodes:
        fam = _node_family(node)
        if fam == "barrier":
            continue
        is_mega = node.execution.moe.megamoe_geometry.present
        if not (bound_plan is not None or is_mega or _is_collective_node(node)):
            continue
        src_stage = node.sharding.source_stage.value_or(node.stage)
        stage_ranks = topology.ranks(replica, src_stage)
        if not stage_ranks:
            raise ModelingError(f"transport_stage_ranks_missing:{node.op_id}:r{replica}:s{src_stage}")
        eff_src_rank, memo_key = (stage_ranks[0] if source_rank is None else source_rank), None
        plan: BandCollectivePlan | None
        if bound_plan is not None:
            action, plan = _reshard_for_collective_node_logical(node, parallel, source_rank=eff_src_rank), bound_plan
        elif is_mega:
            action, plan = _megamoe_phase_plans_logical(node, topology, replica=replica, stack=stack)
            if action is None:
                continue
        else:
            action = _reshard_for_collective_node_logical(node, parallel, source_rank=eff_src_rank)
            if action is None:
                continue
            group_sharding, expansion_mode = _group_sharding(node, parallel), _expansion_mode(node)
            protocol = _collective_execution(node).protocol
            algorithm = protocol.value.algorithm if protocol.present else None
            group_options, node_dtype = _collective_group_options(group_sharding), _node_primary_dtype_text(node)
            eff_dtype = protocol.value.dtype if protocol.present else (node_dtype if node_dtype else None)
            topo_snapshot: _EpTopologySnapshot | None = None
            action_key: _EpExplicitActionSpec | ReshardAction = action
            if ep_projections is not None and action.axis == "ep" and not scope_to_replica:
                groups = (action.group_ranks,) if action.group_ranks else topology.groups(
                    "ep", replica, action.source_stage.value if action.source_stage.present else src_stage,
                    sharding=group_sharding, metadata=group_options,
                )
                action_key = _ep_plan_action_key(action)
                memo_key = (
                    id(topology), groups, action_key, fam, src_stage, stack,
                    eff_dtype, expansion_mode, algorithm,
                )
                if (prior := ep_projections.get(memo_key)) is not None:
                    receipt = prior["receipt"]
                    if receipt is not None and prior["replica"] != replica:
                        receipt = _receipt_for_replica(receipt, replica)
                    out[node.op_id] = {**prior, "replica": int(replica), "reshard": action, "receipt": receipt}
                    continue
                if action.kind not in {"none", "local_slice", "p2p"}:
                    topo_snapshot = _topology_ep_snapshot(topology)
            if topo_snapshot is not None:
                target_groups = (
                    (tuple(int(rank) for rank in action.group_ranks),)
                    if action.group_ranks else tuple(
                        tuple(int(r) for r in grp)
                        for grp in topology.groups(
                            "ep", replica, action.source_stage.value_or(src_stage),
                            sharding=EMPTY_OP_SHARDING_CONTRACT, metadata=group_options,
                        )
                        if len(grp) > 1
                    )
                )
                resolved_algo = str(algorithm).strip() if algorithm else None
                cached_groups = _cached_ep_band_groups(
                    topo_snapshot, target_groups, action_key, stack,
                    eff_dtype, expansion_mode, resolved_algo,
                )
                plan = (
                    _BandCollectivePlan(
                        family=cached_groups[0], groups=cached_groups[1], topology=topology,
                        group_axis=cached_groups[2], group_size=cached_groups[3],
                    )
                    if cached_groups is not None else None
                )
            else:
                plan = build_band_collective_plan_from_reshard(
                    topology, action, replica=replica, stage=src_stage, stack=stack, expansion_mode=expansion_mode,
                    collective_algorithm=algorithm,
                    dtype=eff_dtype,
                    metadata=group_options,
                )
        src_filter = frozenset(stage_ranks) if (scope_to_replica and stage_ranks) else None
        validated_ids: set[int] = set()
        obligations = (
            _transport_record(plan.directed_obligations(source_ranks=src_filter), validated_ids=validated_ids)
            if plan is not None else None
        )
        axis, size = resolve_op_comm_group_spec_logical(node, parallel)
        if plan is not None:
            resolved_axis = plan.group_axis if plan.group_axis else axis
            resolved_size = plan.resolved_group_size if plan.resolved_group_size else size
        else:
            assert action is not None
            resolved_axis, resolved_size = action.group_axis, action.group_size
        receipt = (
            _transport_record(
                publish_evaluated_transport_receipt(
                    obligations, op_id=node.op_id, replica=int(replica), stage=src_stage,
                    family=fam, group_axis=resolved_axis, group_size=resolved_size,
                ),
                validated_ids=validated_ids,
            ) if obligations is not None else None
        )
        out[node.op_id] = {
            "op_id": node.op_id, "family": fam, "replica": int(replica), "stage": src_stage,
            "group_axis": resolved_axis, "group_size": resolved_size, "reshard": action, "plan": plan,
            "lowered": tuple(g.lowered for g in plan.groups) if plan is not None else (),
            "obligations": obligations, "receipt": receipt,
        }
        if memo_key is not None and receipt is not None and ep_projections is not None:
            ep_projections[memo_key] = out[node.op_id]
    return out


def resolve_directed_transport_obligation_logical(
    node: LogicalOpNode, *, topology: Topology, replica: int, bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> DirectedTransportProjection | None:
    """Bind one SSA node to its directed plan and required evaluated receipt."""
    try:
        entry = project_directed_transport_obligations_logical(
            (node,), topology=topology, replica=replica, bound_plan=bound_plan, ep_projections=ep_projections,
        ).get(node.op_id)
    except (ModelingError, ValueError) as exc:
        raise ModelingError(f"transport_projection_failed:r{replica}:{node.op_id}:{exc}") from exc
    if entry is not None and entry["receipt"] is not None:
        return entry
    declared_wire = _node_declared_wire_bytes(node)
    has_required_wire = (
        declared_wire > 0.0 if declared_wire is not None
        else (_is_collective_node(node) and bool(_node_raw_shape(node) or node.sharding.peer_traffic.present))
    )
    if has_required_wire and _node_family(node) != "barrier":
        raise ModelingError(f"transport_obligation_missing:r{replica}:{node.op_id}")
    return None


def _slots_from_cache_abi(abi: CacheStateABI) -> tuple[StateSlotRef, ...]:
    role = abi.component_role
    if role in _ENGRAM_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "engram_ple_table", abi.scope, abi.native_layer, abi.producer_key, "read"),)
    if role in _INDEX_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "dsa_sparse_index", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _MLA_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "mla_latent_rope", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _SWA_STATE_ROLES or (role in _KV_STATE_ROLES and (abi.window.present or abi.compression_ratio > 1)):
        return (StateSlotRef(abi.producer_key, "swa_window", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    if role in _KV_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "standard_kv", abi.scope, abi.native_layer, abi.producer_key, "read_write"),)
    depth = max(1, int(abi.rollback_slots if abi.rollback_slots else (abi.checkpoint_slots if abi.checkpoint_slots else 1)))
    if role in _RECOVER_STATE_ROLES:
        return (StateSlotRef(abi.producer_key, "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth),)
    slots = [StateSlotRef(abi.producer_key, "linear_conv_recurrent", abi.scope, abi.native_layer, abi.producer_key, "read_write")]
    if abi.rollback_slots > 0 or abi.checkpoint_slots > 0 or any(p.plane_id == "replay_records" for p in abi.planes):
        slots.append(StateSlotRef(f"{abi.producer_key}.recover_ssm", "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth))
    return tuple(slots)


def _tag_parameter_node_logical(node: LogicalOpNode, *, scope: str = "body", category: str = "") -> LogicalOpNode:
    lowering, token_work = node.execution.lowering, node.execution.token_work
    if lowering.linear_role.present and token_work.parameter_id.present:
        return node
    fam = _node_family(node)
    if not category and not node.quant.packed_weight_bytes.value_or(0) and fam not in _PARAM_TAG_EXEMPT_FAMILIES:
        return node
    if not category and node.execution.matrix.present:
        category = domain_id_text(node.execution.matrix.value.quant_category)
    if node.op_id.startswith("draft") or node.role == "draft":
        scope = "draft"
    elif node.op_id.startswith(("vision", "media")) or category in {"vision", "projector"}:
        scope = "vision"
    elif node.op_id.startswith("dit.") or category == "dit":
        scope = "diffusion"
    (_, role), (_, parameter) = linear_parameter_metadata(node.op_id, category, layer=node.layer_idx, scope=scope, family=fam)
    return replace(node, execution=replace(
        node.execution,
        lowering=replace(lowering, linear_role=lowering.linear_role if lowering.linear_role.present else Slot.of(OpFamilyId(role))),
        token_work=replace(token_work, parameter_id=token_work.parameter_id if token_work.parameter_id.present else Slot.of(ParameterSelectorId(parameter))),
    ))


def _logical_projection_input_node(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> str:
    for dep_id in node.data_deps:
        producer = by_id.get(dep_id)
        if producer is None:
            return dep_id
        pfam = _node_family(producer)
        if pfam == "quantize" and producer.data_deps:
            return producer.data_deps[0]
        if pfam not in _SIBLING_PROJECTION_FAMILIES:
            return dep_id
    return node.data_deps[0] if node.data_deps else ""


def _derive_sibling_group_keys_logical(nodes: Sequence[LogicalOpNode]) -> dict[str, str]:
    by_id = {node.op_id: node for node in nodes}
    buckets: dict[tuple[str, int, int, str, str, str], list[LogicalOpNode]] = {}
    for node in nodes:
        fam = _node_family(node)
        if node.layer_idx < 0 or fam not in _SIBLING_PROJECTION_FAMILIES:
            continue
        lowering = node.execution.lowering
        block = lowering.structure_block.text_or("")
        if lowering.structure_role.text_or("") == "residual" or not block:
            continue
        if not (input_id := _logical_projection_input_node(node, by_id)):
            continue
        op_scope = "draft" if (node.role == "draft" or node.op_id.startswith("draft")) else "target"
        ffn_cat = node.execution.moe.ffn_category.text_or("")
        shard_tag = ffn_cat if ffn_cat else ("attn_out" if fam in {"o_projection", "down_projection"} else "col_tp")
        buckets.setdefault((op_scope, int(node.stage), int(node.layer_idx), block, input_id, shard_tag), []).append(node)
    result: dict[str, str] = {}
    for (op_scope, stage, layer, block, input_id, shard_tag), members in buckets.items():
        if len(members) < _PAIR_LEN and not any(_node_family(m) in _PACKED_SIBLING_FAMILIES or bool(m.ports.packed_projection_slices) for m in members):
            continue
        group_key = f"{op_scope}:s{stage}.l{layer}.{block}.{shard_tag}:{input_id}"
        for member in members:
            result[member.op_id] = group_key
    return result


def _layer_context_maps(
    nodes: Sequence[LogicalOpNode], scopes: dict[str, _Scope], quant_plan: RuntimeQuantPlan,
) -> tuple[set[tuple[str, int]], dict[tuple[str, int], str], set[tuple[str, int]], set[tuple[str, int]]]:
    """Collect structural per-layer MoE, attention-kind, Engram/PLE, and RecoverSSM flags."""
    moe_layers: set[tuple[str, int]] = set()
    attn_style: dict[tuple[str, int], str] = {}
    engram_layers: set[tuple[str, int]] = set()
    recover_layers: set[tuple[str, int]] = set()
    for abi in quant_plan.all_cache_abis():
        lkey: tuple[str, int] = (abi.scope, int(abi.native_layer))
        if abi.component_role in _ENGRAM_STATE_ROLES:
            engram_layers.add(lkey)
        elif abi.component_role in _MLA_STATE_ROLES:
            attn_style.setdefault(lkey, "mla")
        elif abi.component_role in _INDEX_STATE_ROLES:
            prev = lookup_or(attn_style, lkey, "gqa")
            attn_style[lkey] = "dsa" if prev in {"mla", "dsa"} else prev
        elif abi.component_role in _SWA_STATE_ROLES or (abi.window.present or abi.compression_ratio > 1):
            attn_style.setdefault(lkey, "swa")
        elif abi.component_role == "recurrent_state":
            attn_style.setdefault(lkey, "kda" if "kda" in abi.recipe_abi_id else "gdn")
    for node in nodes:
        if node.layer_idx < 0:
            continue
        fam, lkey = _node_family(node), (scopes[node.op_id], int(node.layer_idx))
        if node.execution.lowering.structure_block.text_or("") == "ffn" and (
            fam in _MOE_SIGNAL_FAMILIES or node.execution.moe.expert_slot_weight_kind.present or node.execution.moe.routing_basis.present
        ):
            moe_layers.add(lkey)
        if fam.startswith("engram_") or node.execution.token_work.table_id.present:
            engram_layers.add(lkey)
        if fam == "recover_ssm" or node.execution.recurrent.recover_ssm.value_or(False):
            recover_layers.add(lkey)
        if fam in _LINEAR_ATTN_FAMILIES:
            is_kda = fam == "kda" or node.execution.recurrent.recurrent_attention_kind.text_or("") == "kda"
            attn_style[lkey] = "kda" if is_kda else lookup_or(attn_style, lkey, "gdn")
        elif fam in _LATENT_ATTN_FAMILIES:
            attn_style[lkey] = "dsa" if fam in {"dsa", "indexer", "lightning_indexer", "pooled_indexer"} else lookup_or(attn_style, lkey, "mla")
        elif fam == "compressed_attention":
            attn_style.setdefault(lkey, "swa")
    return moe_layers, attn_style, engram_layers, recover_layers


def _classify_node_region(
    node: LogicalOpNode, *, op_scope: _Scope, sibling_key: str,
    moe_layers: set[tuple[str, int]], attn_style: dict[tuple[str, int], str], engram_layers: set[tuple[str, int]],
) -> tuple[SemanticRegionKind, str, str]:
    fam = _node_family(node)
    block, role = node.execution.lowering.structure_block.text_or(""), node.execution.lowering.structure_role.text_or("")
    lkey = (op_scope, int(node.layer_idx))
    style, is_collective = lookup_or(attn_style, lkey, "gqa"), _is_collective_node(node)
    norm_sub = "hyper_connection" if fam == "mhc" else ("attn_residual" if fam == "attn_res_prefix" else "layernorm")
    if op_scope == "vision":
        return ("reshard_collective" if is_collective else "vision_projector", "mm_encoder_projector", "vision")
    if fam in _SPEC_CONTROL_FAMILIES or node.execution.recurrent.operation.text_or("") in _SPEC_COMMIT_STAGES or node.execution.speculation.ngram_speculator.present:
        return "speculative_control", "spec_decode", "spec"
    if op_scope == "diffusion" and node.layer_idx >= 0:
        if is_collective:
            return "reshard_collective", "dit_denoise_block", f"coll:{fam}"
        if sibling_key and fam in _LINEAR_PROJ_FAMILIES and role != "residual":
            return "linear_projection", "dit_denoise_block", sibling_key
        return "dit_denoise", "dit_denoise_block", block if block else "dit"
    if node.layer_idx < 0:
        if is_collective:
            is_logits = (
                block == "head" or node.execution.token_work.vocab_size.present
                or domain_id_text(node.execution.lowering.linear_role) in _LOGITS_LINEAR_ROLES
                or node.ports.primary_output == Slot.of(_LOGITS_PORT) or "logits" in node.op_id
            )
            return "reshard_collective", ("lm_head_sampler" if is_logits else "vocab_parallel_embedding"), f"coll:{fam}"
        if fam == "embedding":
            return "embedding_table", "vocab_parallel_embedding", "embed"
        if fam in {"logits", "sampling", "tensor_select"}:
            return "embedding_table", "lm_head_sampler", "lm_head"
        return "norm_residual", "layernorm", "boundary"
    if fam.startswith("engram_") or node.execution.token_work.table_id.present or (not block and lkey in engram_layers):
        return "embedding_table", "per_layer_embedding", "engram_ple"
    if block == "ffn" and lkey in moe_layers:
        if role == "residual" or fam in _NORM_RESIDUAL_FAMILIES:
            return "norm_residual", norm_sub, "ffn_norm"
        return "moe_block", "routed_experts", "moe"
    if is_collective:
        sub = "mlp" if block == "ffn" else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention"))
        return "reshard_collective", sub, f"coll:{fam}"
    if role == "residual" or fam in _NORM_RESIDUAL_FAMILIES:
        return "norm_residual", norm_sub, block if block else "norm"
    if fam in _LINEAR_ATTN_FAMILIES or (block == "attention" and style in {"gdn", "kda"} and fam not in _LINEAR_PROJ_FAMILIES and fam != "quantize"):
        return "linear_attention", ("kda_linear_attn" if style == "kda" else "gdn_linear_attn"), "linear_attn"
    if fam in _LATENT_ATTN_FAMILIES or (fam in _SOFTMAX_ATTN_FAMILIES and style in {"mla", "dsa"}):
        return "latent_attention", ("dsa_attention" if style == "dsa" else "mla_attention"), "latent_attn"
    if fam in _SOFTMAX_ATTN_FAMILIES:
        return "softmax_attention", ("swa_attention" if style == "swa" else "gqa_attention"), "softmax_attn"
    if fam in _LINEAR_PROJ_FAMILIES:
        sub = "mlp" if block == "ffn" else ("mla_attention" if style in {"mla", "dsa"} else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention")))
        return "linear_projection", sub, sibling_key if sibling_key else f"{block}:{fam}"
    return "norm_residual", ("mlp" if block == "ffn" else "layernorm"), block if block else "elem"


def _topological_nodes(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    by_id, seen, already_topo = {node.op_id: node for node in nodes}, set[str](), True
    for node in nodes:
        if any(dep in by_id and dep not in seen for dep in node.data_deps):
            already_topo = False
            break
        seen.add(node.op_id)
    if already_topo:
        return tuple(nodes)
    indeg = {node.op_id: sum(1 for dep in node.data_deps if dep in by_id) for node in nodes}
    succs: dict[str, list[str]] = {node.op_id: [] for node in nodes}
    for node in nodes:
        for dep in node.data_deps:
            if dep in succs:
                succs[dep].append(node.op_id)
    ready, ordered, idx = [node.op_id for node in nodes if indeg[node.op_id] == 0], list[LogicalOpNode](), 0
    while idx < len(ready):
        cur = ready[idx]
        idx += 1
        ordered.append(by_id[cur])
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(ordered) == len(nodes):
        return tuple(ordered)
    present = {node.op_id for node in ordered}
    return tuple(ordered) + tuple(node for node in nodes if node.op_id not in present)


def _unique_op_ids(op_ids: Iterable[str]) -> tuple[str, ...]:
    return tuple({op_id: None for op_id in op_ids})


def _is_recover_scope(scope: str) -> TypeGuard[Literal["target", "draft"]]:
    return scope in {"target", "draft"}


class _DraftRegion(TypedDict):
    scope: _Scope
    stage: int
    layer: int
    kind: SemanticRegionKind
    subgraph_kind: str
    sibling_group_key: str
    nodes: list[LogicalOpNode]
    state_slots: list[StateSlotRef]


def _attach_state_slots(
    draft_regions: list[_DraftRegion], *, quant_plan: RuntimeQuantPlan,
    stack_id: str, default_scope: _Scope, recover_layers: set[tuple[str, int]],
) -> None:
    """Bind ``StateSlotRef``s 1:1 from ``RuntimeQuantPlan`` or stateless DiT layer states."""
    by_scope_layer: dict[tuple[str, int], list[_DraftRegion]] = {}
    for entry in draft_regions:
        if entry["layer"] >= 0:
            by_scope_layer.setdefault((entry["scope"], entry["layer"]), []).append(entry)
    seen_slot_ids: set[str] = set()

    def _place_slot(slot: StateSlotRef) -> None:
        if slot.slot_id in seen_slot_ids or not (candidates := lookup_or(by_scope_layer, (slot.scope, slot.native_layer), ())):
            return
        preferred = lookup_or(_SLOT_PREFERRED_REGIONS, slot.kind, ())
        target_reg = next((reg for pref in preferred for reg in candidates if reg["kind"] == pref), candidates[0])
        target_reg["state_slots"].append(slot)
        seen_slot_ids.add(slot.slot_id)

    if stack_id == "diffusion-native" or default_scope == "diffusion":
        for reg_scope, layer_idx in sorted(by_scope_layer):
            if reg_scope == "diffusion":
                _place_slot(StateSlotRef(f"diffusion.l{layer_idx}.stateless_dit", "stateless_dit", "diffusion", layer_idx, "", "none", 0))
        return
    for abi in quant_plan.all_cache_abis():
        for slot in _slots_from_cache_abi(abi):
            _place_slot(slot)
    for lkey in sorted(recover_layers):
        slot_scope, layer_idx = lkey
        if not _is_recover_scope(slot_scope):
            continue
        if not any(s.kind == "recover_ssm_ring" for reg in lookup_or(by_scope_layer, lkey, ()) for s in reg["state_slots"]):
            prod_key = f"{slot_scope}.l{layer_idx}.recurrent_state"
            _place_slot(StateSlotRef(f"{prod_key}.recover_ssm", "recover_ssm_ring", slot_scope, layer_idx, prod_key, "commit", 1))


def _region_reshards(
    nodes: Iterable[LogicalOpNode], parallel: ParallelSpec, source_rank: int | None, *, unbound: Iterable[ReshardAction] = (),
) -> tuple[ReshardAction, ...]:
    reshards = list(unbound)
    for node in nodes:
        if _is_collective_node(node) and (action := _reshard_for_collective_node_logical(node, parallel, source_rank=source_rank)) is not None and action.irreducible:
            reshards.append(action)
    return tuple(reshards)


def _node_has_fused_moe_work(node: LogicalOpNode) -> bool:
    work = node.execution.lowering.resource_work
    return (
        node.quant.matrix_epilogue.present
        or (work.present and work.value.total_aiv_ops > 0.0)
        or (node.execution.matrix.present and node.execution.matrix.value.variant.text_or("") in _FUSED_MOE_MATRIX_VARIANTS)
    )


def build_semantic_regions_logical(
    nodes: Sequence[LogicalOpNode], *, parallel: ParallelSpec, quant_plan: RuntimeQuantPlan,
    stack_id: str = "", scope: _Scope = "target", source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Project pure SSA ``LogicalOpNode``s into acyclic single-source ``SemanticRegion``s."""
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError(f"semantic_regions_quant_plan_required:{type(quant_plan).__name__}")
    if not nodes:
        return ()
    from mindie_agent.sim.prediction.frontend.moe_slot_builders import (
        derive_moe_phase_op_ids_logical,
    )

    eff_scope: _Scope = "diffusion" if stack_id == "diffusion-native" else scope
    ordered = _topological_nodes(tuple(_tag_parameter_node_logical(node, scope=eff_scope) for node in nodes))
    scopes = {node.op_id: _node_scope(node, default_scope=eff_scope) for node in ordered}
    sibling_keys = _derive_sibling_group_keys_logical(ordered)
    moe_layers, attn_style, engram_layers, recover_layers = _layer_context_maps(ordered, scopes, quant_plan)
    draft_regions: list[_DraftRegion] = []
    op_to_reg: dict[str, int] = {}
    ancestors: list[set[int]] = []
    latest_by_key: dict[tuple[str, int, int, SemanticRegionKind, str, str], int] = {}
    for node in ordered:
        op_sc, sib_key = scopes[node.op_id], lookup_or(sibling_keys, node.op_id, "")
        kind, sub_kind, gtag = _classify_node_region(
            node, op_scope=op_sc, sibling_key=sib_key, moe_layers=moe_layers, attn_style=attn_style, engram_layers=engram_layers,
        )
        pkey = (op_sc, int(node.stage), int(node.layer_idx), kind, sub_kind, gtag)
        dep_regs = {op_to_reg[d] for d in node.data_deps if d in op_to_reg}
        cand = latest_by_key.get(pkey)
        if cand is not None and not any(cand in ancestors[dr] for dr in dep_regs if dr != cand):
            draft_regions[cand]["nodes"].append(node)
            if sib_key and not draft_regions[cand]["sibling_group_key"]:
                draft_regions[cand]["sibling_group_key"] = sib_key
            op_to_reg[node.op_id] = cand
            if added := ({a for dr in dep_regs if dr != cand for a in ancestors[dr]} - ancestors[cand]):
                for anc_set in ancestors:
                    if cand in anc_set:
                        anc_set.update(added)
        else:
            r_idx = len(draft_regions)
            draft_regions.append({
                "scope": op_sc, "stage": max(0, int(node.stage)), "layer": int(node.layer_idx),
                "kind": kind, "subgraph_kind": sub_kind,
                "sibling_group_key": sib_key if kind == "linear_projection" else "",
                "nodes": [node], "state_slots": [],
            })
            op_to_reg[node.op_id] = r_idx
            new_anc = {r_idx}
            for dr in dep_regs:
                new_anc.update(ancestors[dr])
            ancestors.append(new_anc)
            latest_by_key[pkey] = r_idx

    _attach_state_slots(draft_regions, quant_plan=quant_plan, stack_id=stack_id, default_scope=eff_scope, recover_layers=recover_layers)
    all_consumed = {dep for node in ordered for dep in node.data_deps}
    external_consumers = {dep for node in ordered for dep in node.data_deps if dep in op_to_reg and op_to_reg[dep] != op_to_reg[node.op_id]}
    regions: list[SemanticRegion] = []
    for idx, entry in enumerate(draft_regions):
        r_nodes = entry["nodes"]
        op_ids = tuple(node.op_id for node in r_nodes)
        op_id_set = set(op_ids)
        entry_ids = _unique_op_ids(dep for node in r_nodes for dep in node.data_deps if dep not in op_id_set)
        exit_ids = _unique_op_ids(n.op_id for n in r_nodes if n.op_id in external_consumers or n.op_id not in all_consumed) or (op_ids[-1],)
        reshards = _region_reshards(r_nodes, parallel, source_rank)
        if entry["kind"] == "moe_block":
            ep_ids = tuple(n.op_id for n in r_nodes if (w := _node_declared_wire_bytes(n)) is not None and w > 0.0)
            work_ids = tuple(n.op_id for n in r_nodes if _node_has_fused_moe_work(n))
            moe_phases = derive_moe_phase_op_ids_logical(r_nodes, ep_transport_ids=ep_ids, fused_work_ids=work_ids)
        else:
            moe_phases = ()
        layer_tag = f"l{entry['layer']}" if entry["layer"] >= 0 else "boundary"
        regions.append(SemanticRegion(
            region_id=f"{entry['scope']}:s{entry['stage']}.{layer_tag}.{entry['kind']}#{idx}",
            kind=entry["kind"], subgraph_kind=entry["subgraph_kind"], scope=entry["scope"],
            stage=entry["stage"], layer=entry["layer"], op_ids=op_ids, entry_op_ids=entry_ids,
            exit_op_ids=exit_ids, sibling_group_key=entry["sibling_group_key"],
            state_slots=tuple(entry["state_slots"]), irreducible_reshards=reshards, moe_phase_op_ids=moe_phases,
        ))
    return tuple(regions)


def _iter_mask_bits(mask: int) -> list[int]:
    indices: list[int] = []
    while mask:
        lsb = mask & -mask
        indices.append(lsb.bit_length() - 1)
        mask ^= lsb
    return indices


def _reattach_region_reachability(
    ordered: Sequence[LogicalOpNode], succs: Mapping[str, list[str]], op_to_reg: Mapping[str, int], n_regs: int,
) -> tuple[dict[str, int], dict[str, int], list[int]]:
    def _propagate(node_seq: Iterable[LogicalOpNode], neighbors: Mapping[str, Sequence[str]]) -> dict[str, int]:
        masks: dict[str, int] = {}
        for node in node_seq:
            mask = 0
            for nbr in neighbors[node.op_id]:
                if (reg := op_to_reg.get(nbr)) is not None:
                    mask |= 1 << reg
                if nbr_mask := masks.get(nbr):
                    mask |= nbr_mask
            masks[node.op_id] = mask
        return masks

    op_anc = _propagate(ordered, {n.op_id: n.data_deps for n in ordered})
    op_desc = _propagate(reversed(ordered), {n.op_id: succs[n.op_id] for n in ordered})
    reg_preds = [0] * n_regs
    for node in ordered:
        if (r_idx := op_to_reg.get(node.op_id)) is not None:
            reg_preds[r_idx] |= op_anc[node.op_id] & ~(1 << r_idx)
    reg_anc = [0] * n_regs
    for idx in range(n_regs):
        anc_mask = 1 << idx
        frontier = reg_preds[idx] & ~anc_mask
        while frontier:
            anc_mask |= frontier
            next_frontier = 0
            for cur in _iter_mask_bits(frontier):
                if cur < idx:
                    anc_mask |= reg_anc[cur]
                else:
                    next_frontier |= reg_preds[cur]
            frontier = next_frontier & ~anc_mask
        reg_anc[idx] = anc_mask
    return op_anc, op_desc, reg_anc


def _reattach_candidate_regions(
    node: LogicalOpNode, kept_pairs: Sequence[tuple[SemanticRegion, list[str]]], removed_to_kept: Mapping[str, int],
    dep_regs: set[int], succ_regs: set[int], in_regs: int, out_regs: int,
) -> list[int]:
    stage, layer = max(0, int(node.stage)), int(node.layer_idx)
    want_kind: SemanticRegionKind = "reshard_collective" if _is_collective_node(node) else "norm_residual"
    ordered_cands, seen = list[int](), set[int]()

    def _add(idx: int) -> None:
        if 0 <= idx < len(kept_pairs) and idx not in seen:
            seen.add(idx)
            ordered_cands.append(idx)

    for idx in _iter_mask_bits(in_regs & out_regs):
        _add(idx)
    fusion = node.execution.fusion
    boundary = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    for src_id in (boundary.value.replaced_occurrences if boundary.present else fusion.fusion_semantic_ids):
        if src_id in removed_to_kept:
            r_idx = removed_to_kept[src_id]
            if kept_pairs[r_idx][0].stage == stage and kept_pairs[r_idx][0].layer == layer:
                _add(r_idx)
    same_layer = [idx for idx in (*sorted(dep_regs), *sorted(succ_regs)) if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer]
    for idx in same_layer:
        if kept_pairs[idx][0].kind == want_kind:
            _add(idx)
    for idx in same_layer:
        _add(idx)
    for idx in range(len(kept_pairs) - 1, -1, -1):
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer:
            _add(idx)
    return ordered_cands


def _can_attach_acyclic(cand: int, in_regs: int, out_regs: int, reg_anc: Sequence[int]) -> bool:
    cand_bit = 1 << cand
    other_in, other_out = in_regs & ~cand_bit, out_regs & ~cand_bit
    if (other_in & other_out) or (reg_anc[cand] & other_out):
        return False
    forbidden = cand_bit | other_out
    return not any(reg_anc[r_in] & forbidden for r_in in _iter_mask_bits(other_in))


def _attach_new_nodes_acyclic(
    kept_pairs: list[tuple[SemanticRegion, list[str]]], op_to_reg: dict[str, int],
    removed_to_kept: Mapping[str, int], ordered: Sequence[LogicalOpNode], new_nodes: Sequence[LogicalOpNode], default_scope: _Scope,
) -> None:
    succs: dict[str, list[str]] = {node.op_id: [] for node in ordered}
    for node in ordered:
        for dep in node.data_deps:
            if dep in succs:
                succs[dep].append(node.op_id)
    op_anc, op_desc, reg_anc = _reattach_region_reachability(ordered, succs, op_to_reg, len(kept_pairs))
    unattached, used_ids = {n.op_id for n in new_nodes}, {reg.region_id for reg, _ in kept_pairs}
    for node in new_nodes:
        in_regs, out_regs = op_anc[node.op_id], op_desc[node.op_id]
        dep_regs = {op_to_reg[d] for d in node.data_deps if d in op_to_reg}
        succ_regs = {op_to_reg[s] for s in succs[node.op_id] if s in op_to_reg}
        chosen = next((c for c in _reattach_candidate_regions(node, kept_pairs, removed_to_kept, dep_regs, succ_regs, in_regs, out_regs) if _can_attach_acyclic(c, in_regs, out_regs, reg_anc)), None)
        if chosen is None:
            chosen = len(kept_pairs)
            r_kind: SemanticRegionKind = "reshard_collective" if _is_collective_node(node) else "norm_residual"
            stage, layer_tag = max(0, int(node.stage)), (f"l{int(node.layer_idx)}" if int(node.layer_idx) >= 0 else "boundary")
            rid = f"{default_scope}:s{stage}.{layer_tag}.{r_kind}#reattach_{chosen}"
            while rid in used_ids:
                rid += "_x"
            used_ids.add(rid)
            kept_pairs.append((SemanticRegion(rid, r_kind, "layernorm", default_scope, stage, int(node.layer_idx), (node.op_id,), (), (node.op_id,)), []))
            reg_anc.append(1 << chosen)
        kept_pairs[chosen][1].append(node.op_id)
        op_to_reg[node.op_id] = chosen
        unattached.discard(node.op_id)
        chosen_bit, chosen_anc = 1 << chosen, reg_anc[chosen]
        for r_in in _iter_mask_bits(in_regs & ~chosen_bit):
            chosen_anc |= reg_anc[r_in]
        reg_anc[chosen] = chosen_anc
        trigger = out_regs | chosen_bit
        for r_idx in range(len(reg_anc)):
            if reg_anc[r_idx] & trigger:
                reg_anc[r_idx] |= chosen_anc
        stack, visited = [nxt for nxt in succs[node.op_id] if nxt in unattached], set[str]()
        while stack:
            cur = stack.pop()
            if cur not in visited:
                visited.add(cur)
                op_anc[cur] |= chosen_bit
                stack.extend(nxt for nxt in succs[cur] if nxt in unattached and nxt not in visited)


def reattach_semantic_regions_logical(
    regions: tuple[SemanticRegion, ...], nodes: Sequence[LogicalOpNode], *,
    parallel: ParallelSpec | None = None, source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Keep region ``op_ids``, boundaries, and bound reshards 1:1 grounded on SSA nodes."""
    if not regions:
        return ()
    present, region_ids = {node.op_id for node in nodes}, {oid for r in regions for oid in r.op_ids}
    if region_ids == present:
        if parallel is None:
            return regions
        node_by_id, updated, changed = {node.op_id: node for node in nodes}, list[SemanticRegion](), False
        for reg in regions:
            next_reshards = _region_reshards((node_by_id[oid] for oid in reg.op_ids), parallel, source_rank, unbound=(a for a in reg.irreducible_reshards if not a.op_id))
            changed = changed or next_reshards != reg.irreducible_reshards
            updated.append(replace(reg, irreducible_reshards=next_reshards) if next_reshards != reg.irreducible_reshards else reg)
        return tuple(updated) if changed else regions
    ordered = _topological_nodes(nodes)
    node_by_id = {node.op_id: node for node in ordered}
    order_index = {node.op_id: idx for idx, node in enumerate(ordered)}
    kept_pairs: list[tuple[SemanticRegion, list[str]]] = []
    op_to_reg, removed_to_kept = dict[str, int](), dict[str, int]()
    for reg in regions:
        if not (surviving := [oid for oid in reg.op_ids if oid in present]):
            continue
        r_idx = len(kept_pairs)
        kept_pairs.append((reg, surviving))
        for oid in surviving:
            op_to_reg[oid] = r_idx
        for oid in reg.op_ids:
            if oid not in present:
                removed_to_kept[oid] = r_idx
    if new_nodes := [node for node in ordered if node.op_id not in op_to_reg]:
        _attach_new_nodes_acyclic(kept_pairs, op_to_reg, removed_to_kept, ordered, new_nodes, regions[0].scope)
    all_consumed = {dep for node in ordered for dep in node.data_deps}
    ext_used = {dep for node in ordered for dep in node.data_deps if dep in op_to_reg and op_to_reg[dep] != op_to_reg.get(node.op_id)}
    rebuilt: list[SemanticRegion] = []
    for reg, member_list in kept_pairs:
        surviving_ids = tuple(sorted(_unique_op_ids(member_list), key=order_index.__getitem__))
        s_set = set(surviving_ids)
        entry_ids = _unique_op_ids(dep for oid in surviving_ids for dep in node_by_id[oid].data_deps if dep not in s_set)
        exit_ids = _unique_op_ids(oid for oid in surviving_ids if oid in ext_used or oid not in all_consumed) or (surviving_ids[-1],)
        moe_phases = tuple((phase, matched) for phase, oids in reg.moe_phase_op_ids if (matched := tuple(oid for oid in oids if oid in s_set)))
        reshards = (
            _region_reshards((node_by_id[oid] for oid in surviving_ids), parallel, source_rank, unbound=(a for a in reg.irreducible_reshards if not a.op_id))
            if parallel is not None else tuple(a for a in reg.irreducible_reshards if (not a.op_id) or (a.op_id in s_set))
        )
        rebuilt.append(replace(reg, op_ids=surviving_ids, entry_op_ids=entry_ids, exit_op_ids=exit_ids, irreducible_reshards=reshards, moe_phase_op_ids=moe_phases))
    return tuple(rebuilt)


def ports_for_nodes_logical(nodes: Sequence[LogicalOpNode]) -> PortSet:
    """Derive typed boundary ports natively from a pure SSA ``LogicalOpNode`` sequence."""
    consumed = {dep for node in nodes for dep in node.data_deps}
    tensor_in, tensor_out, state_out, event_in, event_out = (
        list[TensorPortSpec](), list[TensorPortSpec](), list[StatePortSpec](), list[EventPortSpec](), list[EventPortSpec](),
    )
    for node in nodes:
        fam = _node_family(node)
        native_rep = domain_id_text(node.execution.lowering.native_kind)
        representation = native_rep if native_rep else fam
        in_fmt = node.quant.input_format.text_or("")
        act_fmt = node.quant.activation_format.value.value if node.quant.activation_format.present else ""
        in_dt = node.quant.input_dtype.value.value if node.quant.input_dtype.present else ""
        input_dtype = in_fmt if in_fmt else (act_fmt if act_fmt else in_dt)
        out_fmt = node.quant.output_format.text_or("")
        output_dtype = out_fmt if out_fmt else (node.quant.output_dtype.value.value if node.quant.output_dtype.present else "")
        if not node.data_deps:
            if fam != "barrier":
                tensor_in.append(TensorPortSpec(f"input.{node.op_id}", "in", representation, dtype=input_dtype, scope="cohort", readiness="external"))
            event_in.append(EventPortSpec(f"ready.{node.op_id}", "in", "ready", scope="cohort", readiness="external"))
        if node.op_id not in consumed and fam not in _NO_TENSOR_OUT_FAMILIES:
            tensor_out.append(TensorPortSpec(f"output.{node.op_id}", "out", representation, dtype=output_dtype, scope="request", readiness="producer_complete"))
            event_out.append(EventPortSpec(f"complete.{node.op_id}", "out", "complete", scope="request", readiness="producer_complete"))
        if fam == "token_commit":
            event_out.append(EventPortSpec(f"commit.{node.op_id}", "out", "commit", scope="request", readiness="producer_complete"))
        elif fam in {"sampling", "acceptance"}:
            event_out.append(EventPortSpec(("sample." if fam == "sampling" else "accept.") + node.op_id, "out", "complete", scope="request", readiness="producer_complete"))
    if any(_node_family(node) == "token_commit" for node in nodes):
        state_out.append(StatePortSpec("state.token_committed", "out", "token_position", scope="request", readiness="producer_complete"))
    return PortSet(tensor_in=tuple(tensor_in), tensor_out=tuple(tensor_out), state_out=tuple(state_out), event_in=tuple(event_in), event_out=tuple(event_out))


def _require_port_dtype(value: str | None, error: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelingError(error)
    return value.strip().lower()


def _merge_half_open_intervals(intervals: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return ()
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        if lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _elem_span_bytes(lo_el: int, hi_el: int, elem_bits: int) -> tuple[int, int]:
    return (lo_el * elem_bits) // _BITS_PER_BYTE, (hi_el * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE


def _byte_intervals_for_2d_view(
    shape: tuple[int, int], strides: tuple[int, int], offset: int, elem_bits: int,
) -> tuple[tuple[int, int], ...]:
    u, k = int(shape[0]), int(shape[1])
    if u <= 0 or k <= 0 or elem_bits <= 0:
        return ()
    s_o, s_k, off = int(strides[0]), int(strides[1]), int(offset)
    if s_o == 0 and s_k == 0:
        lo_b, hi_b = _elem_span_bytes(off, off + 1, elem_bits)
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if (s_o == k and s_k == 1) or (s_k == u and s_o == 1) or (u == 1 and s_k == 1) or (k == 1 and s_o == 1):
        lo_b, hi_b = _elem_span_bytes(off, off + u * k, elem_bits)
        return ((lo_b, hi_b),) if lo_b >= 0 and hi_b > lo_b else ()
    if s_k == 1 and s_o >= 0 and u <= _MAX_EXPLICIT_STRIDE_ROWS:
        return _merge_half_open_intervals([_elem_span_bytes(off + idx * s_o, off + idx * s_o + k, elem_bits) for idx in range(u)])
    corners = (off, off + (u - 1) * s_o, off + (k - 1) * s_k, off + (u - 1) * s_o + (k - 1) * s_k)
    lo_el, hi_el = min(corners), max(corners) + 1
    return (_elem_span_bytes(lo_el, hi_el, elem_bits),) if lo_el >= 0 else ()


def _chase_value_alias(
    value: LoweringValue, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> tuple[LoweringValue, int]:
    cur = value
    layout = cur.get("layout")
    total_offset = _field_int(layout.get("offset", 0) or 0) if _mapping(layout) else 0
    seen: set[str] = set()
    while True:
        raw_alias = cur.get("alias_of")
        alias = str(raw_alias).strip() if raw_alias else ""
        if not alias or alias in seen:
            break
        seen.add(alias)
        target_prod, _, target_out = alias.partition(".")
        candidates = outputs_by_id.get(target_prod) or outputs_by_id.get(alias)
        if not candidates:
            break
        nxt = next((c for c in candidates if target_out and str(c.get("output") if c.get("output") is not None else "") == target_out), candidates[0])
        nxt_layout = nxt.get("layout")
        if _mapping(nxt_layout):
            total_offset += _field_int(nxt_layout.get("offset", 0) or 0)
        cur = nxt
    return cur, max(0, total_offset)


class _ContractionBinding(TypedDict):
    role: Literal["a", "b"]
    allocation_id: str
    version: int
    shape: tuple[int, int]
    strides: tuple[int, ...]
    offset: int
    dtype: str
    elem_bits: int
    layout_kind: str
    byte_intervals: tuple[tuple[int, int], ...]
    tensor_value: TensorValue
    backing_kind: str
    k_injective_map: bool
    broadcast: bool
    producer: str
    port: str
    linear_role: NotRequired[str]
    parameter_id: NotRequired[str]
    block_shape: NotRequired[tuple[int, int]]


def _make_contraction_binding(
    *, role: Literal["a", "b"], alloc_id: str, version: int, shape: tuple[int, int], strides: tuple[int, ...],
    offset: int, dtype: str, elem_bits: int, layout_kind: str, byte_intervals: tuple[tuple[int, int], ...],
    backing_kind: str, k_injective_map: bool, broadcast: bool, producer: str, port: str, quant: str = "",
) -> _ContractionBinding:
    tv_strides = (strides[0], strides[1]) if len(strides) == _MATRIX_2D_RANK else (shape[1], 1)
    tv = TensorValue(
        producer=producer, dtype=parse_dtype_code(dtype), layout=TensorLayout(shape, tv_strides, offset, shape),
        output=port, quant=quant, layout_kind=parse_operand_layout_kind(layout_kind), storage=alloc_id, state_version=Slot.of(version),
    )
    return {
        "role": role, "allocation_id": alloc_id, "version": version, "shape": shape, "strides": strides,
        "offset": offset, "dtype": dtype, "elem_bits": elem_bits, "layout_kind": layout_kind,
        "byte_intervals": byte_intervals, "tensor_value": tv, "backing_kind": backing_kind,
        "k_injective_map": k_injective_map, "broadcast": broadcast, "producer": producer, "port": port,
    }


def _resolve_root_backing(
    value: LoweringValue, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
    default_prod: str, default_out: str, default_version: int,
) -> tuple[str, str, str, int, int]:
    root, chased_off = _chase_value_alias(value, outputs_by_id)
    root_storage = str(root.get("storage") if root.get("storage") is not None else "").strip()
    root_prod = str(root.get("producer") or default_prod).strip()
    root_out = str(root.get("output") or default_out).strip()
    alloc_id = root_storage if root_storage else f"act:{root_prod}:{root_out}"
    ver_raw = root.get("state_version")
    version = int(ver_raw) if (type(ver_raw) is int and ver_raw >= 0) else default_version
    return alloc_id, root_prod, root_out, version, chased_off


def _bind_explicit_contraction_port(
    port: TensorGeometry, *, op_id: str, role: Literal["a", "b"], expected_shape: tuple[int, int],
    abi_dtype: str, outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding:
    raw_prod = port.producer.value.value if port.producer.present else ""
    raw_port_name = port.producer_port.value.value if port.producer_port.present else port.port.value
    raw_version = port.data_version.value_or(0)
    version = raw_version if isinstance(raw_version, int) and raw_version >= 0 else 0
    dtype = _require_port_dtype(port.dtype.value.value if port.dtype.present else abi_dtype, f"contraction_operand_dtype_required:{op_id}:{role}")
    elem_bits = _elem_bits_for_dtype(dtype)
    layout = port.layout.value_or(TensorLayoutDeclaration())
    raw_shape = port.shape.value_or(layout.shape.value_or(()))
    shape_2d = (raw_shape[0], raw_shape[1]) if len(raw_shape) == _MATRIX_2D_RANK else expected_shape
    explicit_strides: tuple[int, int] | None = (layout.strides[0], layout.strides[1]) if len(layout.strides) == _MATRIX_2D_RANK else None
    offset, layout_kind = layout.offset, (layout.format if layout.format else _DEFAULT_LAYOUT_STRIDED)
    alloc_id, backing_kind = "", ""
    if raw_prod and raw_prod in outputs_by_id:
        candidates = outputs_by_id[raw_prod]
        matched = next((c for c in candidates if raw_port_name and str(c.get("output") if c.get("output") is not None else "") == raw_port_name), candidates[0])
        alloc_id, _, _, version, chased_off = _resolve_root_backing(
            matched, outputs_by_id, raw_prod, raw_port_name if raw_port_name else _DEFAULT_PORT_OUT, version,
        )
        backing_kind, offset = "activation_producer", offset + chased_off
        matched_layout = matched.get("layout")
        if explicit_strides is None and _mapping(matched_layout):
            m_strides = matched_layout.get("strides")
            if _array(m_strides) and len(m_strides) == _MATRIX_2D_RANK:
                explicit_strides = (_field_int(m_strides[0]), _field_int(m_strides[1]))
    eff_strides: tuple[int, int] | tuple[()] = explicit_strides if explicit_strides is not None else (
        (shape_2d[1], 1) if layout_kind == _DEFAULT_LAYOUT_STRIDED else ()
    )
    if eff_strides:
        byte_intervals = _byte_intervals_for_2d_view(shape_2d, eff_strides, offset, elem_bits)
    else:
        span_b = (shape_2d[0] * shape_2d[1] * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        base_b = (offset * elem_bits) // _BITS_PER_BYTE
        byte_intervals = ((base_b, base_b + span_b),) if span_b > 0 else ()
    return _make_contraction_binding(
        role=role, alloc_id=alloc_id, version=version, shape=shape_2d, strides=eff_strides,
        offset=offset, dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind=backing_kind, k_injective_map=False, broadcast=any(s == 0 for s in eff_strides),
        producer=raw_prod, port=raw_port_name if raw_port_name else role,
    )


def _classify_weight_layout(
    raw_layout: str, *, wt_dtype: str, n: int, k: int, bits_b: int, weight_bytes: float,
) -> tuple[OperandLayoutKind, tuple[int, ...], tuple[int, int] | None, bool]:
    has_full_bytes = weight_bytes * _BITS_PER_BYTE >= n * k * bits_b
    tok = str(raw_layout).strip().lower().replace("-", "_") if raw_layout else ""
    wt_tok = str(wt_dtype).strip().lower().replace("-", "_") if wt_dtype else ""
    if tok in _KNOWN_STRIDED_LAYOUTS and wt_tok not in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "strided", (k, 1), None, has_full_bytes
    if any(tok.startswith(prefix) for prefix in _KNOWN_NZ_LAYOUT_PREFIXES):
        c0 = lookup_or(_FRACTAL_NZ_C0_BY_BITS, bits_b, _FRACTAL_NZ_M0)
        if "_c0_" in tok and (tail := tok.rsplit("_c0_", 1)[-1]).isdigit() and int(tail) > 0:
            c0 = int(tail)
        return "fractal_nz", (), (_FRACTAL_NZ_M0, c0), has_full_bytes
    if tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS or wt_tok in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "packed_subbyte", (k, 1), None, has_full_bytes
    return "opaque", (), None, False


def _lowering_layout_shape_matches(layout: _Value, m: int, k: int) -> bool:
    shape = layout.get("shape") if _mapping(layout) else None
    if not shape:
        return False
    if _array(shape) or _mapping(shape) or isinstance(shape, (str, bytes, bytearray)):
        return tuple(shape) == (m, k)
    raise TypeError(f"'{type(shape).__name__}' object is not iterable")


def _bind_activation_from_producer_logical(
    node: LogicalOpNode, *, m: int, k: int, act_dtype: str,
    nodes_by_id: Mapping[str, LogicalOpNode], outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding | None:
    from mindie_agent.sim.prediction.values.uses import producer_input_values_logical

    act_val = next((v for v in producer_input_values_logical(node, outputs_by_id=outputs_by_id) if v.get("role") == "activation"), None)
    if act_val is None:
        return None
    prod_id = str(act_val.get("producer") or "").strip()
    if not prod_id or prod_id not in nodes_by_id:
        return None
    act_out = str(act_val.get("output") or _DEFAULT_PORT_OUTPUT)
    alloc_id, root_prod, root_out, version, chased_off = _resolve_root_backing(act_val, outputs_by_id, prod_id, act_out, 0)
    dtype = _require_port_dtype(act_val.get("dtype") or act_dtype, f"contraction_operand_dtype_required:{node.op_id}:a")
    elem_bits, layout = _elem_bits_for_dtype(dtype), act_val.get("layout")
    raw_strides = layout.get("strides") if _mapping(layout) else None
    lk_norm = str(act_val.get("layout_kind") or "").strip().lower()
    layout_kind = lk_norm if lk_norm else _DEFAULT_LAYOUT_STRIDED
    strides: tuple[int, int] | tuple[()]
    if _array(raw_strides) and len(raw_strides) == _MATRIX_2D_RANK and all(type(s) is int for s in raw_strides) and _lowering_layout_shape_matches(layout, m, k):
        strides = (_field_int(raw_strides[0]), _field_int(raw_strides[1]))
    elif layout_kind == _DEFAULT_LAYOUT_STRIDED:
        strides = (k, 1)
    else:
        strides = ()
    byte_intervals = (
        _byte_intervals_for_2d_view((m, k), strides, chased_off, elem_bits) if strides
        else ((((chased_off * elem_bits) // _BITS_PER_BYTE), ((chased_off + m * k) * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE),)
    )
    return _make_contraction_binding(
        role="a", alloc_id=alloc_id, version=version, shape=(m, k), strides=strides, offset=chased_off,
        dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind="activation_producer", k_injective_map=layout_kind == _DEFAULT_LAYOUT_STRIDED,
        broadcast=False, producer=root_prod, port=root_out,
    )


def _bind_placed_checkpoint_weight_logical(
    node: LogicalOpNode, *, n: int, k: int, wt_dtype: str, op_scope: str, quant_plan: RuntimeQuantPlan | None,
) -> _ContractionBinding | None:
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    packed_wb = float(node.quant.packed_weight_bytes.value_or(0))
    weight_bytes = packed_wb if packed_wb > 0.0 else operands.weight_bytes.value_or(0.0)
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    explicit_wid = backing.allocation_id.value.value if backing.allocation_id.present else ""
    cat = domain_id_text(matrix.quant_category)
    has_placement = bool(
        explicit_wid or (cat and weight_bytes > 0.0 and (isinstance(quant_plan, RuntimeQuantPlan) or node.quant.weight_dtype.present or node.quant.weight_format.present))
    )
    if not has_placement or weight_bytes <= 0.0:
        return None
    problem = matrix.catlass_problem
    raw_base = problem.value.b_base_byte.value_or(0) if problem.present else 0
    raw_ver = problem.value.b_version.value_or(0) if problem.present else 0
    base_byte = raw_base if type(raw_base) is int and raw_base >= 0 else 0
    version = raw_ver if type(raw_ver) is int and raw_ver > 0 else backing.weight_tensor_version.value_or(backing.tensor_version.value_or(0))
    alloc_id = explicit_wid if explicit_wid else f"weight:{op_scope}:l{int(node.layer_idx)}:{cat}:{node.op_id}"
    dtype = _require_port_dtype(wt_dtype, f"contraction_operand_dtype_required:{node.op_id}:b")
    elem_bits = _elem_bits_for_dtype(dtype)
    declared_layout = (
        node.quant.weight_layout.text_or("")
        or backing.weight_representation.text_or("")
        or backing.prepared_checkpoint_weight_layout.text_or("")
    )
    raw_layout = declared_layout if declared_layout else _DEFAULT_LAYOUT_STRIDED
    layout_kind, strides, block_shape, k_injective_map = _classify_weight_layout(raw_layout, wt_dtype=dtype, n=n, k=k, bits_b=elem_bits, weight_bytes=weight_bytes)
    span_bytes = int(math.ceil(weight_bytes - _CEIL_EPS))
    byte_intervals = ((base_byte, base_byte + span_bytes),) if span_bytes > 0 else ()
    offset_elems = (base_byte * _BITS_PER_BYTE) // elem_bits if elem_bits > 0 else 0
    binding = _make_contraction_binding(
        role="b", alloc_id=alloc_id, version=version, shape=(n, k), strides=strides, offset=offset_elems,
        dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind, byte_intervals=byte_intervals,
        backing_kind="checkpoint_weight", k_injective_map=k_injective_map, broadcast=False, producer="", port="weight", quant=cat,
    )
    if node.execution.lowering.linear_role.present:
        binding["linear_role"] = node.execution.lowering.linear_role.value.value
    if node.execution.token_work.parameter_id.present:
        binding["parameter_id"] = node.execution.token_work.parameter_id.value.value
    if block_shape is not None:
        binding["block_shape"] = block_shape
    return binding


def bind_contraction_operands_logical(
    nodes: Sequence[LogicalOpNode], *, quant_plan: RuntimeQuantPlan | None = None, scope: _Scope = "target",
) -> dict[str, tuple[_ContractionBinding, _ContractionBinding]]:
    """Join producer ``TensorValue`` views and placed checkpoint weights onto contraction SSA nodes."""
    from mindie_agent.sim.prediction.values.typed import produced_values_logical

    if not nodes:
        return {}
    tagged = tuple(_tag_parameter_node_logical(node, scope=scope) for node in nodes)
    nodes_by_id = {node.op_id: node for node in tagged}
    outputs_by_id: dict[str, tuple[LoweringValue, ...]] = {n.op_id: tuple(produced_values_logical(n)) for n in tagged}
    bindings: dict[str, tuple[_ContractionBinding, _ContractionBinding]] = {}
    for node in tagged:
        if node.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        shape = _explicit_matrix_shape(node)
        if len(shape) != _GEMM_SHAPE_RANK:
            continue
        m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
        if m <= 0 or n <= 0 or k <= 0 or node.execution.lowering.matrix_groups.value_or(1) != 1:
            continue
        primary_dt = _node_primary_dtype_text(node)
        act_dt = (
            (node.quant.activation_format.value.value if node.quant.activation_format.present else "")
            or node.quant.input_format.text_or("")
            or (node.quant.input_dtype.value.value if node.quant.input_dtype.present else "")
            or (node.logical_inputs[0].dtype.value if node.logical_inputs else primary_dt)
        )
        wt_dt = node.quant.weight_format.text_or("") or (node.quant.weight_dtype.value.value if node.quant.weight_dtype.present else "") or primary_dt
        explicit_ports = node.ports.tensor_inputs if node.ports.tensor_inputs else node.ports.input_port_versions
        if len(explicit_ports) >= _PAIR_LEN:
            bindings[node.op_id] = (
                _bind_explicit_contraction_port(explicit_ports[0], op_id=node.op_id, role="a", expected_shape=(m, k), abi_dtype=act_dt, outputs_by_id=outputs_by_id),
                _bind_explicit_contraction_port(explicit_ports[1], op_id=node.op_id, role="b", expected_shape=(n, k), abi_dtype=wt_dt, outputs_by_id=outputs_by_id),
            )
            continue
        bind_a_opt = _bind_activation_from_producer_logical(node, m=m, k=k, act_dtype=act_dt, nodes_by_id=nodes_by_id, outputs_by_id=outputs_by_id)
        bind_b_opt = _bind_placed_checkpoint_weight_logical(node, n=n, k=k, wt_dtype=wt_dt, op_scope=_node_scope(node, default_scope=scope), quant_plan=quant_plan)
        if bind_a_opt is not None and bind_b_opt is not None:
            bindings[node.op_id] = (bind_a_opt, bind_b_opt)
    return bindings


def _program_triggers_logical(nodes: Sequence[LogicalOpNode]) -> tuple[tuple[str, int, str], ...]:
    counts = Counter(_node_family(node) for node in nodes)
    return tuple((family, counts[family], _TRIGGERS[family]) for family in sorted(SERVICE_FAMILIES) if counts[family])
