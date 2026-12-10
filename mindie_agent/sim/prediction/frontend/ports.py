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

[Role] Attach boundary ports, service triggers, and single-source ``SemanticRegion``
  pointers to executable operator work without recomputing FLOPs or bytes.
[Invariants] Ports and semantic regions reference existing ``OpSpec.op_id``s,
  ``CacheStateABI`` producer keys, and ``schema/parallel.py:derive_reshard`` without
  mutating any ``OpSpec`` or adding device work.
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

from mindie_agent.sim.catalog.projection_roles import tag_parameter_op
from mindie_agent.sim.ir.bindings import DTypeCode, domain_id_text, parse_dtype_code
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.op_contracts import (
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PeerTrafficRow,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_enums import OperandLayoutKind, parse_operand_layout_kind
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.features import _TRIGGERS, SERVICE_FAMILIES
from mindie_agent.sim.prediction.results import _TransportRecord as _TransportRecord
from mindie_agent.sim.prediction.results import _TransportValue as _TransportValue
from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype, dtype_bytes
from mindie_agent.sim.schema.json_wire import (
    _array,
    _mapping,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.operators import (
    IterationWork,
    OpSpec,
    TensorPrecisionABI,
)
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
    SemanticRegionGraph,
    SemanticRegionKind,
    StatePortSpec,
    StateSlotKind,
    StateSlotRef,
    TensorPortSpec,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from mindie_agent.contracts.ir.types import MeshAxisName
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
    from mindie_agent.sim.prediction.collectives.protocol import LoweredCollective
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.schema.json_wire import PlainJsonValue

_DRAFT_SCOPES = frozenset({"draft", "mtp", "dspark", "standalone_draft"})
_VISION_FAMILIES = frozenset({
    "aligner_w1", "aligner_w1_bias", "aligner_w2", "aligner_w2_bias",
    "patchmergerv2_proj0", "patchmergerv2_proj2",
    "spatial_merge_concat", "temporal_pool_spatial_merge",
    "deepstack_feature_concat",
})
_COLLECTIVE_FAMILIES = frozenset({
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "pp_p2p", "tp_allreduce", "matmul_reduce_scatter", "allgather_matmul", "all_gather_matmul",
    "engram_ids", "engram_broadcast", "kv_offload_exchange",
})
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
_VALID_QUANT_PAYLOAD_BITS = frozenset({_FP4_BITS, _BITS_PER_BYTE, _FP16_BITS, _FP32_BITS})
_VALID_QUANT_SCALE_BITS = frozenset({_BITS_PER_BYTE, _FP16_BITS, _FP32_BITS})
_SCALE_PORT_NAMES = frozenset({
    "scale", "scales", "x_scale", "input_scale", "activation_scales",
    "output_scale", "output_scales", "scale_out", "scales_out",
})
_SCALE_FORMAT_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "none": "",
    "ue8m0": "fp8_e8m0",
    "uint64": "int64",
    "packed_int64_fp32": "int64",
    "packed_uint64_fp32": "int64",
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
_MOE_SIGNAL_FAMILIES = frozenset({
    "router", "topk", "routing", "grouped_gemm", "moe", "moe_init_routing", "mc2_protocol",
})
_LINEAR_ATTN_FAMILIES = frozenset({
    "gdn", "gdn_gating", "gdn_output", "gdn_prepare", "gdn_state", "kda",
    "causal_conv1d", "causal_conv1d_fn", "short_convolution", "conv_state_copy",
    "recurrent_local", "recurrent_output", "recurrent_scan", "recurrent_vector",
    "triangular_solve", "norm_gate", "state_gather", "state_scatter", "state_transfer",
})
_LATENT_ATTN_FAMILIES = frozenset({
    "mla", "dsa", "indexer", "lightning_indexer", "pooled_indexer",
    "index_pool", "index_projection", "indexer_slot_manage", "key_pool",
})
_SOFTMAX_ATTN_FAMILIES = frozenset({
    "attention", "compressed_attention", "attention_qk", "attention_pv",
    "attention_softmax", "attention_merge", "attention_metadata", "rotary",
    "cache_store", "cache_load", "cache_transfer", "kv_cache_write",
    "kv_offload_d2h", "kv_offload_h2d", "dcp_logsumexp_attention_update",
    "qkv_preprocess",
})
_LINEAR_PROJ_FAMILIES = frozenset({
    "qkv_projection", "gate_up_projection", "gate_projection",
    "o_projection", "output_projection", "down_projection",
    "projection", "gemm", "mxfp4_weight_supply",
})
_NORM_RESIDUAL_FAMILIES = frozenset({
    "rmsnorm", "layernorm", "rmsnorm_quant", "add_rmsnorm_quant",
    "mhc", "attn_res_prefix",
})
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


def _is_mesh_axis_name(value: str) -> TypeGuard[MeshAxisName]:
    return value in MESH_AXES


_Value = TypeVar("_Value")


def _field_int(value: _Value) -> int:
    if isinstance(value, (int, float, str, bytes, bytearray, memoryview, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(
        f"int() argument must be a string, a bytes-like object or a real number, not '{type(value).__name__}'"
    )


def _transport(op: OpSpec) -> TransportExecutionDeclaration:
    return op.execution.transport.value_or(TransportExecutionDeclaration())


def _collective_execution(op: OpSpec) -> CollectiveExecutionDeclaration:
    return _transport(op).collective.value_or(CollectiveExecutionDeclaration())


def _expansion_mode(op: OpSpec) -> str | None:
    mode = _collective_execution(op).hccl_expansion_mode
    if mode.present:
        return "AI_CPU" if mode.value == "AICPU" else mode.value
    core = op.execution.lowering.execution_core.text_or("")
    return core if core == "CCU_SCHED" else None


def _op_scope(op: OpSpec, *, default_scope: Literal["target", "draft", "vision", "diffusion"]) -> Literal["target", "draft", "vision", "diffusion"]:
    if default_scope == "diffusion":
        return "diffusion"
    if (
        op.phase in {"draft", "draft_prefill"}
        or op.op_id.startswith("draft")
        or (op.capture.present and op.capture.value.producer_scope in _DRAFT_SCOPES)
    ):
        return "draft"
    if (
        op.op_id.startswith("media")
        or op.family.startswith("vision_")
        or "merger" in op.family
        or op.family in _VISION_FAMILIES
    ):
        return "vision"
    return default_scope


def _resolve_mesh_axis_and_width(
    raw_axis: str, parallel: ParallelSpec, sharding: OpShardingContract
) -> tuple[MeshAxisName, int]:
    axis = raw_axis.strip().lower()
    explicit_w = sharding.comm_group_size.value_or(0)
    if axis in {"", "local", "replicated"}:
        return "replicated", 1
    if axis in _LOCAL_TP_AXES:
        width = explicit_w or (int(parallel.etp) if axis == "etp" else int(parallel.tp))
        return "local_tp", max(1, width)
    if axis in _CP_AXES:
        if axis == "dcp_tp":
            width = explicit_w or sharding.tp.value_or(parallel.dcp_tp_gather)
            return "dcp", max(1, width)
        if axis == "dcp_pcp":
            width = explicit_w or sharding.pcp.value_or(parallel.dcp_pcp_factor)
            return "dcp", max(1, width)
        if axis == "dcp_dp":
            width = explicit_w or sharding.dp.value_or(parallel.dcp_dp_width)
            return "dcp", max(1, width)
        if axis == "dcp_a2a":
            default_a2a = int(parallel.dcp_tp_gather) * int(parallel.dcp_dp_width)
            width = explicit_w or sharding.dcp_degree.value_or(default_a2a)
            return "dcp", max(1, width)
        use_pcp = int(parallel.pcp) > 1 and int(parallel.dcp) <= 1
        width = explicit_w or (int(parallel.pcp) if use_pcp else int(parallel.dcp))
        return ("pcp" if use_pcp else "dcp"), max(1, width)
    mesh = axis if _is_mesh_axis_name(axis) else "tp"
    default_widths = {
        "dp": int(parallel.dp), "pp": int(parallel.pp), "tp": int(parallel.tp),
        "pcp": int(parallel.pcp), "dcp": int(parallel.dcp), "ep": int(parallel.ep),
        "local_tp": int(parallel.tp), "replicated": 1,
    }
    return mesh, max(1, explicit_w or default_widths[mesh])


def _is_collective_op(op: OpSpec) -> bool:
    return op.family in _COLLECTIVE_FAMILIES or (op.link_bytes > 0.0 and op.family != "barrier")


def _payload_elem_bytes(dtype_str: str) -> float:
    norm = dtype_str.strip().lower()
    if norm in _COMPOSITE_MX_PAYLOAD_BYTES:
        return _COMPOSITE_MX_PAYLOAD_BYTES[norm]
    return float(dtype_bytes(dtype_str))


def _scale_dtype_text(quant: OpQuantContract, port: TensorGeometry | None = None) -> str:
    if port is not None and port.dtype.present:
        raw = port.dtype.value.value
    elif quant.scale_dtype.present:
        raw = quant.scale_dtype.value.value
    else:
        raw = quant.activation_scale_format.text_or("")
    norm = raw.strip().lower()
    if norm in _SCALE_FORMAT_DTYPE_ALIASES:
        return _SCALE_FORMAT_DTYPE_ALIASES[norm]
    return raw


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
    op: OpSpec, *, prefer_outputs: bool = False,
) -> tuple[TensorGeometry, TensorGeometry] | None:
    """Return ``(payload_port, scale_port)`` when typed ports declare an explicit SSA scale tensor."""
    groups = (
        (op.ports.tensor_outputs, op.ports.tensor_inputs)
        if prefer_outputs else (op.ports.tensor_inputs, op.ports.tensor_outputs)
    )
    for group in groups:
        if len(group) < _PAIR_LEN:
            continue
        payload = next((p for p in group if p.port.value not in _SCALE_PORT_NAMES), None)
        scale = next((p for p in group if p.port.value in _SCALE_PORT_NAMES and _geometry_shape(p)), None)
        if payload is not None and scale is not None:
            return payload, scale
    return None


def _typed_port_shape(
    ports: Sequence[TensorGeometry],
    layout: Slot[TensorLayoutDeclaration],
    legacy: Slot[tuple[int, ...]],
) -> tuple[int, ...]:
    """Read primary shape from typed ``TensorGeometry`` / layout before legacy ``input_shape``/``output_shape``."""
    primary = _primary_tensor_port(ports)
    if primary is not None:
        shape = _geometry_shape(primary)
        if shape:
            return shape
    if layout.present:
        shape = _layout_wire_shape(layout.value)
        if shape:
            return shape
    return tuple(max(0, dim) for dim in legacy.value) if (legacy.present and legacy.value) else ()


def _resolve_collective_dtype_token(op: OpSpec) -> str:
    """Resolve raw collective wire dtype token, preferring explicit SSA payload port dtypes."""
    paired = _paired_scale_port(op, prefer_outputs=op.family == "allgather")
    if paired is not None and paired[0].dtype.present:
        return _require_port_dtype(paired[0].dtype.value.value, f"collective_payload_dtype_required:{op.op_id}")
    raw = op.dtype
    if not raw:
        primary = _primary_tensor_port(op.ports.tensor_outputs if op.ports.tensor_outputs else op.ports.tensor_inputs)
        if primary is not None and primary.dtype.present:
            raw = primary.dtype.value.value
    if not raw and op.quant.payload_dtype.present:
        raw = op.quant.payload_dtype.value.value
    if not raw:
        raw = op.quant.output_format.text_or("")
    if not raw and op.quant.comm_dtype.present:
        raw = op.quant.comm_dtype.value.value
    return _require_port_dtype(raw, f"collective_payload_dtype_required:{op.op_id}")


def _resolve_collective_elem_bytes(op: OpSpec) -> float:
    """Resolve exact wire element width (preserving FP4 ``0.5`` and byte-shaped CP ops)."""
    return _payload_elem_bytes(_resolve_collective_dtype_token(op))


def _resolve_collective_shape(op: OpSpec, width: int) -> tuple[int, ...]:
    """Resolve global activation shape for a collective occurrence, preferring typed SSA port geometry."""
    raw = tuple(max(0, int(d)) for d in (op.local_shape if op.local_shape else op.semantic_shape))
    if op.family == "matmul_reduce_scatter":
        if op.ports.input_shape.present and len(op.ports.input_shape.value) == _MATRIX_2D_RANK:
            return tuple(max(0, dim) for dim in op.ports.input_shape.value)
        if len(raw) >= _GEMM_SHAPE_RANK:
            return (raw[0], raw[1])
        if raw:
            return raw
        typed_out = _typed_port_shape(op.ports.tensor_outputs, op.ports.output_layout, op.ports.output_shape)
        return (typed_out[0] * width, *typed_out[1:]) if (typed_out and width > 1) else typed_out
    if op.family in {"allgather_matmul", "all_gather_matmul"}:
        return (raw[0], raw[2]) if len(raw) >= _GEMM_SHAPE_RANK else raw
    if op.family == "reduce_scatter":
        typed_in = _typed_port_shape(op.ports.tensor_inputs, op.ports.source_layout, op.ports.input_shape)
        if typed_in:
            return typed_in
        if raw and width > 1 and (
            op.sharding.local_tp_applied.value_or(False) or op.sharding.sequence_parallel.present
        ):
            return (raw[0] * width, *raw[1:])
        return raw
    if op.family == "allgather":
        typed_out = _typed_port_shape(op.ports.tensor_outputs, op.ports.output_layout, op.ports.output_shape)
        if typed_out:
            return typed_out
        if raw:
            return raw
        typed_in = _typed_port_shape(op.ports.tensor_inputs, op.ports.source_layout, op.ports.input_shape)
        return (typed_in[0] * width, *typed_in[1:]) if (typed_in and width > 1) else ()
    if op.family == "alltoall" and width > 1:
        if op.recipe in {"dcp_output_lse_exchange", "dcp_output_alltoall"} and raw:
            if op.execution.memory.row_bytes.present:
                eb = _resolve_collective_elem_bytes(op)
                row_bytes = op.execution.memory.row_bytes.value
                if eb > 0.0 and row_bytes % eb == 0:
                    return (width, width, *raw[:-1], int(row_bytes // eb))
            return (width, width, *raw)
        in_port = _primary_tensor_port(op.ports.tensor_inputs)
        if in_port is not None:
            typed_in = _geometry_shape(in_port)
            typed_out = _typed_port_shape(op.ports.tensor_outputs, op.ports.output_layout, op.ports.output_shape)
            if (
                len(typed_in) == _MATRIX_2D_RANK
                and len(typed_out) == _MATRIX_2D_RANK
                and typed_in != typed_out
                and (
                    (typed_in[0] == width * typed_out[0] and typed_out[1] == width * typed_in[1])
                    or (typed_out[0] == width * typed_in[0] and typed_in[1] == width * typed_out[1])
                )
            ):
                return (max(typed_in[0], typed_out[0]), max(typed_in[1], typed_out[1]))
        if op.sharding.local_tp_applied.value_or(False) and len(raw) == _MATRIX_2D_RANK:
            part = op.sharding.local_tp_partition.value_or("column")
            if part in {"group_pair_a", "row"} or op.op_id.endswith(":local_tp:exchange"):
                return (raw[0], width * raw[1])
            return (width * raw[0], raw[1])
    if raw:
        return raw
    typed_out = _typed_port_shape(op.ports.tensor_outputs, op.ports.output_layout, op.ports.output_shape)
    return typed_out if typed_out else _typed_port_shape(op.ports.tensor_inputs, op.ports.source_layout, op.ports.input_shape)


def _resolve_allgather_shard_dim(
    op: OpSpec,
    shape: tuple[int, ...],
) -> int | None:
    """Resolve the tensor coordinate gathered by an AllGather occurrence."""
    ndim = len(shape)
    if ndim == 0:
        return None
    in_s = _typed_port_shape(op.ports.tensor_inputs, op.ports.source_layout, op.ports.input_shape)
    out_s = _typed_port_shape(op.ports.tensor_outputs, op.ports.output_layout, op.ports.output_shape)
    if not out_s:
        out_s = shape
    if len(in_s) == len(out_s) == ndim:
        grown = [idx for idx in range(ndim) if out_s[idx] > in_s[idx]]
        if len(grown) == 1:
            return grown[0]
    if ndim >= _MATRIX_2D_RANK and (
        op.recipe in {"dcp_query_allgather", "draft_features_gather"}
        or op.op_id.endswith("logits_gather")
    ):
        return 1
    return 0


def _group_sharding(op: OpSpec, parallel: ParallelSpec) -> OpShardingContract:
    """Constrain the CP factors to the collective's declared sub-axis."""
    sharding = op.sharding
    axis = _collective_axis(op).strip().lower()
    width = sharding.comm_group_size.value_or(0)
    if axis == "dcp_tp":
        return replace(sharding, tp=Slot.of(sharding.tp.value_or(width or parallel.dcp_tp_gather)), pcp=Slot.of(1), dp=Slot.of(1))
    if axis == "dcp_pcp":
        return replace(sharding, tp=Slot.of(1), pcp=Slot.of(sharding.pcp.value_or(width or parallel.dcp_pcp_factor)), dp=Slot.of(1))
    if axis == "dcp_dp":
        return replace(sharding, tp=Slot.of(1), pcp=Slot.of(1), dp=Slot.of(sharding.dp.value_or(width or parallel.dcp_dp_width)))
    if axis == "dcp_a2a":
        return replace(sharding, tp=Slot.of(sharding.tp.value_or(parallel.dcp_tp_gather)),
                       pcp=Slot.of(1), dp=Slot.of(sharding.dp.value_or(parallel.dcp_dp_width)))
    return sharding


def _collective_group_options(sharding: OpShardingContract) -> dict[str, JsonValue]:
    """Project group geometry for the topology API's wire options."""
    return {
        key: slot.value
        for key, slot in (
            ("dcp_tp_gather", sharding.tp), ("dcp_pcp_factor", sharding.pcp),
            ("dcp_dp_width", sharding.dp), ("comm_group_size", sharding.comm_group_size),
            ("local_tp_width", sharding.local_tp_width), ("local_tp_stride", sharding.local_tp_stride),
        )
        if slot.present
    }


def _resolve_ep_source_rank(op: OpSpec, source_rank: int | None) -> int:
    if source_rank is not None:
        return max(0, source_rank)
    return max(0, op.sharding.ep_rank.value_or(
        op.execution.moe.peer_rank.value_or(_transport(op).representative_rank.value_or(0)),
    ))


def _collective_axis(op: OpSpec, *, default: str = "") -> str:
    group = op.sharding.group_axis
    axis = op.sharding.comm_axis
    if group.present:
        return group.value.value
    if axis.present:
        return axis.value.value
    return default


def resolve_op_comm_group_spec(op: OpSpec, parallel: ParallelSpec) -> tuple[MeshAxisName, int]:
    """Resolve canonical ``(group_axis, group_size)`` for one collective/transport op."""
    raw_axis = _collective_axis(op, default="tp" if op.family == "tp_allreduce" else "")
    if op.family == "pp_p2p" or raw_axis.strip().lower() == "pp":
        return "pp", _PAIR_LEN
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, parallel, op.sharding)
    declared_ranks = _parse_declared_group_ranks(op)
    if len(declared_ranks) > 1:
        width = len(declared_ranks)
    return mesh_axis, width


def _parse_declared_group_ranks(op: OpSpec) -> tuple[int, ...]:
    raw = op.sharding.group_ranks or _collective_execution(op).explicit_group_ranks.value_or(())
    if any(type(r) is not int or r < 0 for r in raw):
        raise ModelingError(f"collective_group_ranks_invalid:{raw}")
    ranks = tuple(raw)
    if len(set(ranks)) != len(ranks):
        raise ModelingError(f"collective_group_ranks_duplicate:{ranks}")
    return ranks


def resolve_transport_rank_groups(topology: Topology, op: OpSpec, replica: int) -> tuple[tuple[int, ...], ...]:
    """Resolve ordered communicator ranks against the occurrence's placed stage."""
    stage = op.sharding.source_stage.value_or(op.stage)
    parallel = topology.parallel
    if not 0 <= replica < parallel.external_dp * parallel.dp or not 0 <= stage < parallel.pp:
        raise ModelingError(f"transport_placement_coordinate_invalid:{op.op_id}:r{replica}:s{stage}")
    local_ranks = frozenset(topology.ranks(replica, stage))
    axis = _collective_axis(op, default="tp")
    groups: tuple[tuple[int, ...], ...]
    if op.family == "pp_p2p" or axis == "pp":
        dest = op.sharding.destination_stage.value_or(stage + 1)
        groups = topology.pipeline_peer_groups(replica, stage, dest)
    else:
        explicit = _parse_declared_group_ranks(op)
        group_sharding = _group_sharding(op, parallel)
        groups = (explicit,) if explicit else topology.groups(
            axis, replica, stage, sharding=group_sharding, metadata=_collective_group_options(group_sharding),
        )
        if explicit:
            base_replica = (replica // parallel.dp) * parallel.dp
            domain = {
                rank for rep in range(base_replica, base_replica + parallel.dp)
                for rank in topology.ranks(rep, stage)
            }
            if not set(explicit).issubset(domain):
                raise ModelingError(f"transport_group_outside_placement:{op.op_id}:{explicit}")
    if not groups or any(
        len(set(group)) != len(group) or local_ranks.isdisjoint(group)
        for group in groups
    ):
        raise ModelingError(f"transport_group_membership_missing:{op.op_id}:r{replica}:s{stage}")
    return groups


def _matrix_to_directed_edges(
    matrix: Sequence[Sequence[float]],
    *,
    group_ranks: tuple[int, ...] = (),
    scale: float = 1.0,
    transpose: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    """Convert a square matrix to off-diagonal integer ``(src, dst, bytes)`` tuples."""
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
            if val <= 0.0:
                continue
            nbytes = int(math.ceil(val - _CEIL_EPS))
            if nbytes > 0 and ranks[s_idx] != ranks[d_idx]:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


def _uniform_peers_to_directed_edges(
    traffic: PeerTraffic,
    *,
    group_ranks: tuple[int, ...] = (),
    storage_block_bytes: int = 1,
) -> tuple[tuple[int, int, int], ...]:
    """Emit explicit directed edges for asymmetric ``uniform_peers`` source_bytes."""
    vals = traffic.source_bytes
    if len(vals) < _PAIR_LEN:
        return ()
    if all(math.isclose(v, vals[0], rel_tol=1e-9, abs_tol=_CEIL_EPS) for v in vals):
        return ()
    size = len(vals)
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    is_transpose = traffic.direction == "transpose"
    denom = float(size - 1)
    edges: list[tuple[int, int, int]] = []
    for s_idx in range(size):
        for d_idx in range(size):
            if s_idx == d_idx or ranks[s_idx] == ranks[d_idx]:
                continue
            raw_val = (vals[d_idx] / denom) if is_transpose else (vals[s_idx] / denom)
            if raw_val <= 0.0:
                continue
            nbytes = math.ceil(raw_val / storage_block_bytes - _CEIL_EPS) * storage_block_bytes
            if nbytes > 0:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


def _peer_byte_matrix(traffic: PeerTraffic) -> tuple[tuple[float, ...], ...]:
    def source_rank(row: PeerTrafficRow) -> int:
        return row.source_rank

    return tuple(
        tuple(payload + scale for payload, scale in zip(row.payload_bytes, row.scale_bytes, strict=True))
        if row.scale_bytes and row.payload_bytes else row.payload_bytes or row.scale_bytes
        for row in sorted(traffic.rows, key=source_rank)
    )


def _extract_directed_peer_edges(
    op: OpSpec, *, group_ranks: tuple[int, ...] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Extract explicit off-diagonal directed peer byte edges."""
    slot = op.sharding.peer_traffic
    if not slot.present:
        return ()
    traffic = slot.value
    if traffic.rows:
        return _matrix_to_directed_edges(
            _peer_byte_matrix(traffic), group_ranks=group_ranks, transpose=traffic.direction == "transpose",
        )
    if traffic.source_bytes:
        # An asymmetric uniform witness divides expected bytes among peers.
        # Round each modeled transfer in complete wire elements.
        dtype = _resolve_collective_dtype_token(op)
        block_bytes, _ = dtype_bytes(dtype).as_integer_ratio()
        return _uniform_peers_to_directed_edges(traffic, group_ranks=group_ranks, storage_block_bytes=block_bytes)
    return tuple(
        (src, dst, math.ceil(cell.payload_bytes - _CEIL_EPS))
        for cell in traffic.cells
        for src, dst in (((cell.source, cell.destination) if traffic.direction == "forward"
                         else (cell.destination, cell.source)),)
        if src != dst and cell.payload_bytes > _CEIL_EPS
    )


def _enrich_reshard_action(
    action: ReshardAction,
    op: OpSpec,
    *,
    source_stage: int | None = None,
    destination_stage: int | None = None,
) -> ReshardAction:
    """Attach typed group ranks, directed peer edges, stage endpoints, and rail ID."""
    group_ranks = action.group_ranks or _parse_declared_group_ranks(op)
    edges = action.directed_peer_bytes or _extract_directed_peer_edges(op, group_ranks=group_ranks)
    current_src_stage = action.source_stage.value if action.source_stage.present else None
    current_dst_stage = action.destination_stage.value if action.destination_stage.present else None
    src_stg = current_src_stage if action.source_stage.present else source_stage
    dst_stg = current_dst_stage if action.destination_stage.present else destination_stage
    eff_kind = action.kind
    raw_coll = op.sharding.collective.value if op.sharding.collective.present else ""
    if edges and eff_kind == "alltoall" and (op.family == "alltoallv" or raw_coll == "alltoallv"):
        eff_kind = "alltoallv"
    if (
        eff_kind == action.kind
        and group_ranks == action.group_ranks
        and edges == action.directed_peer_bytes
        and src_stg == current_src_stage
        and dst_stg == current_dst_stage
    ):
        return action
    return replace(
        action,
        kind=eff_kind,
        group_ranks=group_ranks,
        directed_peer_bytes=edges,
        source_stage=Slot.of(src_stg) if src_stg is not None else Slot(),
        destination_stage=Slot.of(dst_stg) if dst_stg is not None else Slot(),
    )


def _resolve_collective_quant_format(
    op: OpSpec, shape: tuple[int, ...], payload_dtype: str,
) -> QuantFormatSpec | None:
    """Resolve single-source L0 ``QuantFormatSpec`` from explicit SSA scale ports or composite MX dtype."""
    paired = _paired_scale_port(op, prefer_outputs=op.family == "allgather")
    if paired is not None and shape:
        payload_port, scale_port = paired
        ref_shape = _geometry_shape(payload_port)
        if not ref_shape:
            ref_shape = shape
        scale_shape = _geometry_shape(scale_port)
        ndim = len(ref_shape)
        if ndim >= 1 and scale_shape:
            cols = ref_shape[-1]
            payload_bits = (
                _COMPOSITE_MX_QUANT_FORMATS[payload_dtype].payload_bits
                if payload_dtype in _COMPOSITE_MX_QUANT_FORMATS else _elem_bits_for_dtype(payload_dtype)
            )
            scale_dt = (
                scale_port.dtype.value if scale_port.dtype.present
                else (op.quant.scale_dtype.value if op.quant.scale_dtype.present else DTypeCode.FP8_E8M0)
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
                        op.quant.scale_group.value if op.quant.scale_group.present
                        else (cols // units if cols % units == 0 else math.ceil(cols / units))
                    )
                    if cand > 0 and ((math.ceil(cols / cand) + pack - 1) // pack) * pack == units:
                        group_c = cand
            if group_c is not None and payload_bits in _VALID_QUANT_PAYLOAD_BITS and scale_bits in _VALID_QUANT_SCALE_BITS:
                return QuantFormatSpec(
                    format_id=payload_dtype, payload_bits=payload_bits, activation_bits=payload_bits,
                    scale_dtype=scale_dt, scale_elem_bits=scale_bits, group_shape=(1, group_c), scale_pack_multiple=pack,
                )
    if payload_dtype in _COMPOSITE_MX_QUANT_FORMATS:
        return _COMPOSITE_MX_QUANT_FORMATS[payload_dtype]
    return None


_INT_ROW_TOL = 1e-9
_STATISTICAL_TRAFFIC_MODELS = frozenset({
    "probability_moments", "declared_peer_expectation",
    "conditional_source_destination_marginals", "conditional_uniform_destination",
})
_REALIZED_ROUTING_BASES = frozenset({
    "explicit_token_routing_integer", "source_force_eplb_masked_integer_counts",
    "exact_local", "explicit_peer_counts",
})


def _routing_peer_counts(op: OpSpec) -> tuple[tuple[tuple[int, ...], ...], int, str] | None:
    moe = op.execution.moe
    if moe.peer_counts.present:
        matrix = moe.peer_counts.value
        size = len(matrix)
        if size < 1 or any(len(row) != size or any(type(value) is not int or value < 0 for value in row) for row in matrix):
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
    return tuple(tuple(row) for row in cells), _resolve_ep_source_rank(op, None), moe.routing_basis.text_or("explicit_token_routing_integer")


def _resolve_ep_width(op: OpSpec, parallel: ParallelSpec) -> int:
    return max(1, _transport(op).moe_ep_size.value_or(
        op.sharding.comm_group_size.value_or(op.sharding.ep.value_or(parallel.ep)),
    ))


def _resolve_ep_payload_spec(
    op: OpSpec, *, shape: tuple[int, ...], is_combine: bool,
) -> tuple[float, int, float, int, int]:
    """Resolve payload element width, scale geometry, and framed row bytes, preferring typed SSA ports."""
    quant, memory, route = op.quant, op.execution.memory, op.execution.moe.moe_route
    frame = route.value.row_bytes.value_or(0) if route.present else 0
    all_ports = (*op.ports.tensor_inputs, *op.ports.tensor_outputs)
    scale_only = (
        all_ports[0]
        if all_ports and all(p.port.value in _SCALE_PORT_NAMES for p in all_ports)
        else None
    )
    scale_op = (
        op.recipe == "expert_scale_dispatch"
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
        raw_dt = op.dtype
    if scale_op:
        eff_shape = _geometry_shape(scale_only) if scale_only is not None else ()
        return float(dtype_bytes(raw_dt)), math.prod((eff_shape if eff_shape else shape)[1:]), 0.0, 0, frame
    paired = None if (is_combine or frame) else _paired_scale_port(op, prefer_outputs=True)
    if paired is not None:
        payload_port, scale_port = paired
        p_shape, s_shape = _geometry_shape(payload_port), _geometry_shape(scale_port)
        p_dt = payload_port.dtype.value.value if payload_port.dtype.present else raw_dt
        width = op.execution.token_work.row_elements.value_or(p_shape[-1] if p_shape else (shape[-1] if shape else 0))
        s_dt = _scale_dtype_text(quant, scale_port)
        return _payload_elem_bytes(p_dt), max(0, width), (float(dtype_bytes(s_dt)) if s_dt else 1.0), (math.prod(s_shape[1:]) if s_shape else 0), frame
    width = op.execution.token_work.row_elements.value_or(shape[-1] if shape else 0)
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
    traffic: PeerTraffic,
    *,
    source_rank: int,
    is_stat: bool,
    row_bytes: float,
) -> _EpRouteEvidence | None:
    """Extract per-peer outgoing bytes from a ``uniform_peers`` peer_traffic ledger."""
    vals = traffic.source_bytes
    if len(vals) < _PAIR_LEN:
        return None
    size = len(vals)
    eff_rank = source_rank % size
    is_transpose = traffic.direction == "transpose"
    denom = float(size - 1)
    off_diag = tuple(
        (vals[d] / denom) if is_transpose else (vals[eff_rank] / denom)
        for d in range(size)
        if d != eff_rank
    )
    if all(val <= 0.0 for val in off_diag):
        return "zero", ()
    is_uniform = all(math.isclose(v, vals[0], rel_tol=1e-9, abs_tol=_INT_ROW_TOL) for v in vals)
    if is_uniform and not is_stat:
        return "uniform_source_bytes", (vals[eff_rank],)
    if is_stat:
        return "expected_bytes", off_diag
    if row_bytes > 0.0 and all(
        math.isclose(val / row_bytes, float(round(val / row_bytes)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        for val in off_diag if val > 0.0
    ):
        return "exact_rows", tuple(int(round(val / row_bytes)) for val in off_diag if val > 0.0)
    if all(
        math.isclose(val, float(round(val)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        for val in off_diag if val > 0.0
    ):
        return "exact_bytes", tuple(int(round(val)) for val in off_diag if val > 0.0)
    return "expected_bytes", off_diag


def _extract_peer_route_evidence(
    op: OpSpec, *, source_rank: int, is_combine: bool, row_bytes: float,
) -> _EpRouteEvidence:
    """Extract finalized per-peer outgoing traffic for the representative rank."""
    sharding = op.sharding
    moe = op.execution.moe
    routing = _routing_peer_counts(op)
    counts = routing[0] if routing is not None else ()
    basis = moe.routing_basis.text_or("").strip().lower()
    model = sharding.traffic_model.text_or("").strip().lower()
    is_stat = (
        basis in _STATISTICAL_TRAFFIC_MODELS or model in _STATISTICAL_TRAFFIC_MODELS
        or (sharding.ep_transport_mode.value_or(False) and not counts
            and basis not in _REALIZED_ROUTING_BASES and model not in _REALIZED_ROUTING_BASES)
    )
    if sharding.peer_traffic.present:
        traffic = sharding.peer_traffic.value
        matrix = _peer_byte_matrix(traffic)
        if matrix:
            size = len(matrix)
            if any(len(row) != size for row in matrix):
                raise ModelingError("moe_transport_peer_bytes_must_be_square_matrix")
            rank = source_rank % size
            off_diag = tuple(
                matrix[peer][rank] if traffic.direction == "transpose" else matrix[rank][peer]
                for peer in range(size) if peer != rank
            )
            if not any(value > 0.0 for value in off_diag):
                return "zero", ()
            if is_stat:
                return "expected_bytes", off_diag
            if row_bytes > 0.0 and all(
                math.isclose(value / row_bytes, round(value / row_bytes), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
                for value in off_diag if value > 0.0
            ):
                return "exact_rows", tuple(round(value / row_bytes) for value in off_diag if value > 0.0)
            return "exact_bytes", tuple(math.ceil(value - _CEIL_EPS) for value in off_diag if value > 0.0)
        uniform = _uniform_peers_outgoing_evidence(traffic, source_rank=source_rank, is_stat=is_stat, row_bytes=row_bytes)
        if uniform is not None:
            return uniform
    if counts:
        rank = source_rank % len(counts)
        row = tuple(counts[peer][rank] for peer in range(len(counts))) if is_combine else counts[rank]
        outgoing = tuple(value for peer, value in enumerate(row) if peer != rank and value > 0)
        return ("exact_rows", outgoing) if outgoing else ("zero", ())
    return "none", None


def _reshard_from_active_uniform_bytes(
    src: TensorShardingSpec,
    dst: TensorShardingSpec,
    *,
    tensor_role: str,
    shape: tuple[int, ...],
    ep_width: int,
    target_dir_bytes: float,
    payload_eb: float,
    row_bytes: float,
    op_id: str,
) -> ReshardAction:
    """Derive exact uniform EP ReshardAction for active routed bytes without padded-shape inflation."""
    uniform_rf = (ep_width - 1) / float(ep_width)
    if target_dir_bytes <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op_id)
    if row_bytes > 0.0 and uniform_rf > 0.0 and shape:
        active_rows_f = target_dir_bytes / (row_bytes * uniform_rf)
        active_rows_i = int(round(active_rows_f))
        if active_rows_i > 0 and math.isclose(active_rows_f, float(active_rows_i), rel_tol=1e-9, abs_tol=_INT_ROW_TOL):
            active_shape = (active_rows_i, *shape[1:])
            a_src = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
            a_dst = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
            return derive_reshard(a_src, a_dst, elem_bytes=Slot.of(payload_eb), op_id=op_id)
    full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
    if full_bytes > 0.0 and 0.0 < (target_dir_bytes / full_bytes) < 1.0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(payload_eb),
            ep_remote_fraction=Slot.of(target_dir_bytes / full_bytes), op_id=op_id,
        )
    return ReshardAction("alltoall", "ep", ep_width, int(round(target_dir_bytes)), False, "ep_active_uniform_traffic", op_id=op_id)


def _pack_exact_peer_rows(
    src: TensorShardingSpec,
    dst: TensorShardingSpec,
    counts: tuple[int, ...],
    *,
    payload_eb: float,
    elems_per_row: int,
    scale_eb: float,
    scale_elems_per_row: int,
    framed_row_bytes: int,
    op_id: str,
) -> ReshardAction:
    """Pack exact realized per-peer row counts through L0 ``derive_reshard``."""
    if framed_row_bytes > 0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(1),
            peer_slices=Slot.of(tuple(c * framed_row_bytes for c in counts)),
            op_id=op_id,
        )
    if scale_elems_per_row > 0 and scale_eb > 0.0:
        peer_bytes: list[int] = []
        for count in counts:
            p_b = derive_reshard(
                src, dst, elem_bytes=Slot.of(payload_eb),
                remote_slice_shape=Slot.of((count * elems_per_row,)),
                op_id=op_id,
            ).directional_bytes_per_rank
            s_b = derive_reshard(
                src, dst, elem_bytes=Slot.of(scale_eb),
                remote_slice_shape=Slot.of((count * scale_elems_per_row,)),
                op_id=op_id,
            ).directional_bytes_per_rank
            peer_bytes.append(p_b + s_b)
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(tuple(peer_bytes)), op_id=op_id)
    return derive_reshard(
        src, dst, elem_bytes=Slot.of(payload_eb),
        peer_slices=Slot.of(tuple(c * elems_per_row for c in counts)),
        op_id=op_id,
    )


def project_ep_exchange_action(
    op: OpSpec,
    parallel: ParallelSpec,
    *,
    source_rank: int = 0,
) -> ReshardAction:
    """[Cohesive-Pipeline] Single-source L3 publisher of exact per-occurrence EP ``ReshardAction``."""
    if isinstance(source_rank, bool) or not isinstance(source_rank, int) or source_rank < 0:
        raise ModelingError(f"ep_exchange_source_rank_invalid:{source_rank!r}")
    ep_width = _resolve_ep_width(op, parallel)
    if ep_width <= 1:
        return ReshardAction("none", "replicated", 1, 0, False, "ep_single_rank", op_id=op.op_id)
    shape = tuple(max(0, int(d)) for d in (op.local_shape or op.semantic_shape or ()))
    route = op.execution.moe.moe_route
    is_combine = (
        "moe_reverse_transport" in op.execution.fusion.semantic_effects
        or "combine" in op.recipe.lower()
        or (route.present and route.value.route_reverse.value_or(False))
        or op.sharding.transpose_of_source_assignments.value_or(False)
    )
    payload_eb, elems_per_row, scale_eb, scale_elems_per_row, framed_row_bytes = _resolve_ep_payload_spec(
        op, shape=shape, is_combine=is_combine,
    )
    memory = op.execution.memory
    row_bytes = memory.row_bytes.value_or(memory.payload_row_bytes.value_or(0.0))
    if row_bytes <= 0.0:
        row_bytes = (
            float(framed_row_bytes)
            if framed_row_bytes > 0
            else (float(elems_per_row) * payload_eb + float(scale_elems_per_row) * scale_eb)
        )
    tensor_role = op.family or "alltoall"
    token_dim = 0 if shape else None
    src = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(token_dim) if token_dim is not None else Slot()),))
    dst = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(token_dim) if token_dim is not None else Slot()),))
    evidence = _extract_peer_route_evidence(
        op, source_rank=source_rank,
        is_combine=is_combine, row_bytes=row_bytes,
    )
    if evidence[0] == "zero":
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op.op_id)
    if evidence[0] == "uniform_source_bytes":
        src_b = evidence[1][0]
        uniform_rf_up = (ep_width - 1) / float(ep_width)
        shape_matches = (
            bool(shape)
            and row_bytes > 0.0
            and math.isclose(float(shape[0]) * row_bytes * uniform_rf_up, src_b, rel_tol=1e-9, abs_tol=_INT_ROW_TOL)
        )
        if not shape_matches:
            return _reshard_from_active_uniform_bytes(
                src, dst, tensor_role=tensor_role, shape=shape, ep_width=ep_width,
                target_dir_bytes=src_b, payload_eb=payload_eb, row_bytes=row_bytes,
                op_id=op.op_id,
            )
    if evidence[0] == "exact_rows":
        return _pack_exact_peer_rows(
            src, dst, evidence[1],
            payload_eb=payload_eb, elems_per_row=elems_per_row,
            scale_eb=scale_eb, scale_elems_per_row=scale_elems_per_row,
            framed_row_bytes=framed_row_bytes, op_id=op.op_id,
        )
    if evidence[0] == "exact_bytes":
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(evidence[1]), op_id=op.op_id)
    if evidence[0] == "expected_bytes":
        exp_total = max(0.0, math.fsum(evidence[1]))
        full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
        if exp_total <= 0.0:
            return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op.op_id)
        if full_bytes > 0.0 and 0.0 < (exp_total / full_bytes) < 1.0:
            return derive_reshard(
                src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(exp_total / full_bytes), op_id=op.op_id,
            )
        return ReshardAction("alltoall", "ep", ep_width, int(exp_total), False, "ep_expected_traffic", op_id=op.op_id)

    link_raw = float(op.link_bytes or 0.0)
    if link_raw <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op.op_id)
    uniform_rf = (ep_width - 1) / float(ep_width)
    moe = op.execution.moe
    routing_basis = moe.routing_basis.text_or("").strip().lower()
    traffic_model = op.sharding.traffic_model.text_or("").strip().lower()
    eplb = moe.eplb_peak_to_avg.value_or(1.0)
    source_rows = op.execution.token_work.source_rows.value_or(0.0)
    fractional_rows = not math.isclose(source_rows, round(source_rows), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
    is_expected_only = (
        routing_basis in _STATISTICAL_TRAFFIC_MODELS
        or traffic_model in _STATISTICAL_TRAFFIC_MODELS
        or op.sharding.ep_transport_mode.value_or(False)
        or op.sharding.ep_alltoall_overlap_branch.value_or(False)
        or not math.isclose(eplb, 1.0, rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        or fractional_rows
    )
    if is_expected_only:
        full_bytes = float(shape[0]) * row_bytes if shape and row_bytes > 0.0 else 0.0
        eff_rf = link_raw / full_bytes if 0.0 < link_raw < full_bytes else uniform_rf
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(eff_rf), op_id=op.op_id)

    if framed_row_bytes > 0 and shape:
        if shape[0] % ep_width == 0:
            per_peer = (shape[0] // ep_width) * framed_row_bytes
            return derive_reshard(
                src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of((per_peer,) * (ep_width - 1)), op_id=op.op_id,
            )
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(uniform_rf), op_id=op.op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0 and shape:
        p_act = derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=op.op_id)
        s_shape = (shape[0], scale_elems_per_row)
        s_src = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
        s_dst = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
        s_act = derive_reshard(s_src, s_dst, elem_bytes=Slot.of(scale_eb), op_id=op.op_id)
        total_b = p_act.directional_bytes_per_rank + s_act.directional_bytes_per_rank
        if p_act.irreducible and s_act.irreducible:
            return derive_reshard(src, dst, elem_bytes=Slot.of(1), remote_slice_shape=Slot.of((total_b,)), op_id=op.op_id)
        return ReshardAction("alltoall", "ep", ep_width, total_b, False, "ep_alltoall_reshard", op_id=op.op_id)
    return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=op.op_id)


def _reshard_for_collective_op(
    op: OpSpec,
    parallel: ParallelSpec,
    *,
    source_rank: int | None = None,
) -> ReshardAction | None:
    """Derive one per-occurrence ``ReshardAction`` from single-source L0/L3 owners."""
    elem_bytes = _resolve_collective_elem_bytes(op)
    emitted_raw = float(op.link_bytes or 0.0)
    if op.family == "pp_p2p":
        shape = _resolve_collective_shape(op, 2)
        src_stage = op.sharding.source_stage.value_or(op.stage)
        dest = op.sharding.destination_stage.value_or(src_stage + 1)
        delta = (dest - src_stage) or 1
        spec = TensorShardingSpec(
            tensor_role=op.family,
            logical_shape=shape,
            partitions=(AxisPartition("stage", "pp", 1),),
        )
        if emitted_raw <= 0.0:
            action = derive_reshard(
                spec, spec, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=delta,
                remote_slice_shape=Slot.of((0,)), op_id=op.op_id,
                source_stage=Slot.of(src_stage), destination_stage=Slot.of(dest),
            )
        elif shape and math.prod(shape) > 0:
            action = derive_reshard(
                spec, spec, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=delta, op_id=op.op_id,
                source_stage=Slot.of(src_stage), destination_stage=Slot.of(dest),
            )
        else:
            action = derive_reshard(
                spec, spec, elem_bytes=Slot.of(1), pp_stage_delta=delta,
                remote_slice_shape=Slot.of((int(math.ceil(emitted_raw - _CEIL_EPS)),)),
                op_id=op.op_id, source_stage=Slot.of(src_stage), destination_stage=Slot.of(dest),
            )
        return _enrich_reshard_action(action, op, source_stage=src_stage, destination_stage=dest)
    raw_axis = _collective_axis(op, default="tp" if op.family == "tp_allreduce" else "")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, parallel, op.sharding)
    if width <= 1 or mesh_axis == "replicated":
        return None
    raw_coll = op.sharding.collective.value if op.sharding.collective.present else ""
    is_ep_exchange = mesh_axis == "ep" and (
        op.family in {"alltoall", "alltoallv", "mc2_transport", "mc2_protocol"}
        or raw_coll in {"alltoall", "alltoallv"}
    )
    if is_ep_exchange:
        eff_rank = _resolve_ep_source_rank(op, source_rank)
        ep_action = project_ep_exchange_action(op, parallel, source_rank=eff_rank)
        return _enrich_reshard_action(ep_action, op)
    shape = _resolve_collective_shape(op, width)
    declared_ranks = _parse_declared_group_ranks(op)
    if op.family in {"allreduce", "tp_allreduce"}:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", "replicated", 1),), declared_ranks)
    elif op.family in {"reduce_scatter", "matmul_reduce_scatter"}:
        rs_dim = 0 if shape else None
        src = TensorShardingSpec(op.family, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("seq", mesh_axis, width, dim=Slot.of(rs_dim) if rs_dim is not None else Slot()),), declared_ranks)
    elif op.family in {"allgather", "allgather_matmul", "all_gather_matmul", "engram_broadcast"}:
        ag_dim = _resolve_allgather_shard_dim(op, shape)
        src = TensorShardingSpec(op.family, shape, (AxisPartition("shard", mesh_axis, width, dim=Slot.of(ag_dim) if ag_dim is not None else Slot()),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("shard", "replicated", 1, dim=Slot.of(ag_dim) if ag_dim is not None else Slot()),), declared_ranks)
    elif len(shape) >= _MATRIX_2D_RANK:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("dim0", mesh_axis, width, dim=Slot.of(0)),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("dim1", mesh_axis, width, dim=Slot.of(1)),), declared_ranks)
    else:
        src = TensorShardingSpec(op.family, shape, (AxisPartition("src_shard", mesh_axis, width),), declared_ranks)
        dst = TensorShardingSpec(op.family, shape, (AxisPartition("dst_shard", mesh_axis, width),), declared_ranks)
    if emitted_raw <= 0.0:
        action = derive_reshard(src, dst, elem_bytes=Slot.of(elem_bytes), remote_slice_shape=Slot.of((0,)), op_id=op.op_id)
        return _enrich_reshard_action(action, op)
    if shape and math.prod(shape) > 0:
        raw_dt = _resolve_collective_dtype_token(op)
        quant_format = _resolve_collective_quant_format(op, shape, raw_dt)
        if quant_format is not None:
            action = derive_reshard(src, dst, quant_format=Slot.of(quant_format), op_id=op.op_id)
        else:
            action = derive_reshard(src, dst, elem_bytes=Slot.of(elem_bytes), op_id=op.op_id)
        return _enrich_reshard_action(action, op)
    action = derive_reshard(
        src, dst, elem_bytes=Slot.of(1),
        remote_slice_shape=Slot.of((int(math.ceil(emitted_raw - _CEIL_EPS)),)),
        op_id=op.op_id,
    )
    return _enrich_reshard_action(action, op)


def project_rank_reshard_actions(
    ops: Sequence[OpSpec],
    *,
    parallel: ParallelSpec,
    source_rank: int = 0,
) -> dict[str, ReshardAction]:
    """Project final rank-local per-occurrence ``ReshardAction``s keyed by ``op_id``."""
    actions: dict[str, ReshardAction] = {}
    for op in ops:
        if _is_collective_op(op):
            action = _reshard_for_collective_op(op, parallel, source_rank=source_rank)
            if action is not None:
                actions[op.op_id] = action
    return actions


def _megamoe_phase_plans(
    op: OpSpec,
    topology: Topology,
    *,
    replica: int,
    stack: str,
) -> tuple[ReshardAction | None, BandCollectivePlan | None]:
    """Project fused MegaMoE dispatch+combine phases onto one ``BandCollectivePlan``."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        BandCollectiveGroup,
        BandCollectivePlan,
        build_band_collective_plan_from_reshard,
    )

    dispatch = _transport(op).moe_dispatch.value_or(MoeDispatchKernelSpec())
    phases = op.execution.fusion.fusion_phases
    volumes: tuple[tuple[str, float, str], ...] = (
        ("dispatch", dispatch.dispatch_link_bytes, dispatch.dispatch_dtype),
        ("combine", dispatch.combine_link_bytes, dispatch.combine_dtype),
    )
    if phases:
        volumes = tuple(
            (phase.name, phase.link_bytes.value_or(0.0), op.dtype)
            for phase in phases if phase.name in {"dispatch", "combine"}
        )
    if not any(volume for _, volume, _ in volumes) and op.link_bytes:
        volumes = (("dispatch", op.link_bytes, op.dtype),)
    raw_axis = _collective_axis(op, default="ep")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, topology.parallel, op.sharding)
    if width <= 1:
        return None, None
    src_stage = op.sharding.source_stage.value_or(op.stage)
    ranks = _parse_declared_group_ranks(op)
    groups_all: list[BandCollectiveGroup] = []
    total_dir_bytes = 0
    for label, volume, dtype in volumes:
        traffic = op.sharding.peer_traffic
        edges: tuple[tuple[int, int, int], ...] = ()
        if traffic.present:
            phase_cells = tuple(cell for cell in traffic.value.cells if cell.phase == label)
            if phase_cells:
                phase_op = op.with_sharding(replace(
                    op.sharding, peer_traffic=Slot.of(PeerTraffic(cells=phase_cells)),
                ))
                edges = _extract_directed_peer_edges(phase_op, group_ranks=ranks)
        if volume <= 0.0 and not edges:
            continue
        dir_bytes = math.ceil(volume - _CEIL_EPS) if volume > 0.0 else 0
        total_dir_bytes += dir_bytes
        action = ReshardAction(
            "alltoallv" if edges else "alltoall", mesh_axis, width, dir_bytes,
            dir_bytes > 0 or bool(edges), f"megamoe_{label}", op_id=f"{op.op_id}:{label}",
            group_ranks=ranks, directed_peer_bytes=edges,
        )
        plan = build_band_collective_plan_from_reshard(
            topology, action, replica=replica, stage=src_stage,
            stack=stack, expansion_mode=_expansion_mode(op), dtype=dtype or None,
        )
        if plan is not None:
            groups_all.extend(plan.groups)
    combined_action = ReshardAction(
        "alltoall", mesh_axis, width, total_dir_bytes, total_dir_bytes > 0,
        "megamoe_dispatch_combine", op_id=op.op_id, group_ranks=ranks,
    )
    if not groups_all:
        return combined_action, None
    return combined_action, BandCollectivePlan(
        family="alltoall",
        groups=tuple(groups_all),
        topology=topology,
        group_axis=mesh_axis,
        group_size=max(len(g.ranks) for g in groups_all),
    )


def _is_transport_value(value: _Value) -> TypeGuard[_TransportValue]:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if _array(value):
        return all(_is_transport_value(item) for item in value)
    if isinstance(value, dict) and _mapping(value):
        return all(isinstance(key, Hashable) and _is_transport_value(item) for key, item in value.items())
    return False


def _transport_record(record: dict[str, _Value]) -> _TransportRecord:
    # Keep the publisher's original Python containers, including tuple keys.
    if _is_transport_record(record):
        return record
    raise ModelingError("transport_projection_record_invalid")


def _is_transport_record(record: dict[str, _Value]) -> TypeGuard[_TransportRecord]:
    return all(_is_transport_value(value) for value in record.values())


def _is_receipt_groups(value: _TransportValue) -> TypeGuard[Sequence[Sequence[int]]]:
    return _array(value) and all(
        _array(group) and all(isinstance(rank, int) for rank in group) for group in value
    )


def _receipt_for_replica(receipt: _TransportRecord, replica: int) -> _TransportRecord:
    from mindie_agent.sim.prediction.collectives.protocol import _build_receipt_invocation_id

    op_id = receipt["op_id"]
    stage = receipt["stage"]
    group_axis = receipt["group_axis"]
    collective = receipt["collective"]
    communicator_id = receipt["communicator_id"]
    coset_id = receipt["coset_id"]
    groups = receipt["groups"]
    if not (
        isinstance(op_id, str) and isinstance(stage, int) and isinstance(group_axis, str)
        and isinstance(collective, str) and isinstance(communicator_id, str) and isinstance(coset_id, str)
        and _is_receipt_groups(groups)
    ):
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


def project_directed_transport_obligations(
    ops: Sequence[OpSpec],
    *,
    topology: Topology,
    replica: int = 0,
    source_rank: int | None = None,
    stack: str = "default",
    scope_to_replica: bool = False,
    bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> dict[str, DirectedTransportProjection]:
    """Project forward directed pair/port/die/switch transport obligations for collective ops."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan_from_reshard,
        publish_evaluated_transport_receipt,
    )
    out: dict[str, DirectedTransportProjection] = {}
    if bound_plan is not None and len(ops) != 1:
        raise ModelingError("bound_transport_plan_requires_one_occurrence")
    parallel = topology.parallel
    for op in ops:
        if op.family == "barrier":
            continue
        is_mega = op.execution.moe.megamoe_geometry.present
        if not (bound_plan is not None or is_mega or _is_collective_op(op)):
            continue
        src_stage = op.sharding.source_stage.value_or(op.stage)
        stage_ranks = topology.ranks(replica, src_stage)
        if not stage_ranks:
            raise ModelingError(f"transport_stage_ranks_missing:{op.op_id}:r{replica}:s{src_stage}")
        eff_src_rank = stage_ranks[0] if source_rank is None else source_rank
        memo_key = None
        if bound_plan is not None:
            action = _reshard_for_collective_op(op, parallel, source_rank=eff_src_rank)
            plan: BandCollectivePlan | None = bound_plan
        elif is_mega:
            action, plan = _megamoe_phase_plans(op, topology, replica=replica, stack=stack)
            if action is None:
                continue
        else:
            action = _reshard_for_collective_op(op, parallel, source_rank=eff_src_rank)
            if action is None:
                continue
            group_sharding = _group_sharding(op, parallel)
            expansion_mode = _expansion_mode(op)
            protocol = _collective_execution(op).protocol
            algorithm = protocol.value.algorithm if protocol.present else None
            group_options = _collective_group_options(group_sharding)
            if ep_projections is not None and action.axis == "ep" and not scope_to_replica:
                # A directed EP plan covers the entire physical group. Memoize
                # only after resolving the source-specific traffic and rank set.
                groups = (action.group_ranks,) if action.group_ranks else topology.groups(
                    "ep", replica, action.source_stage.value if action.source_stage.present else src_stage,
                    sharding=group_sharding, metadata=group_options,
                )
                memo_key = (
                    id(topology), groups, action, op.family, src_stage, stack, op.dtype,
                    expansion_mode, algorithm,
                )
                prior = ep_projections.get(memo_key)
                if prior is not None:
                    receipt = prior["receipt"]
                    if receipt is not None and prior["replica"] != replica:
                        receipt = _receipt_for_replica(receipt, replica)
                    out[op.op_id] = {**prior, "replica": int(replica), "receipt": receipt}
                    continue
            plan = build_band_collective_plan_from_reshard(
                topology, action, replica=replica, stage=src_stage,
                stack=stack, expansion_mode=expansion_mode, collective_algorithm=algorithm,
                dtype=protocol.value.dtype if protocol.present else op.dtype or None, metadata=group_options,
            )
        src_filter = frozenset(stage_ranks) if (scope_to_replica and stage_ranks) else None
        obligations = _transport_record(plan.directed_obligations(source_ranks=src_filter)) if plan is not None else None
        axis, size = resolve_op_comm_group_spec(op, parallel)
        if plan is not None:
            resolved_axis = plan.group_axis or axis
            resolved_size = plan.resolved_group_size or size
        else:
            assert action is not None
            resolved_axis = action.group_axis
            resolved_size = action.group_size
        receipt = (
            _transport_record(publish_evaluated_transport_receipt(
                obligations, op_id=op.op_id, replica=int(replica), stage=src_stage,
                family=op.family, group_axis=resolved_axis, group_size=resolved_size,
            ))
            if obligations is not None else None
        )
        out[op.op_id] = {
            "op_id": op.op_id, "family": op.family, "replica": int(replica), "stage": src_stage,
            "group_axis": resolved_axis, "group_size": resolved_size, "reshard": action, "plan": plan,
            "lowered": tuple(g.lowered for g in plan.groups) if plan is not None else (),
            "obligations": obligations, "receipt": receipt,
        }
        if memo_key is not None and receipt is not None and ep_projections is not None:
            ep_projections[memo_key] = out[op.op_id]
    return out


def resolve_directed_transport_obligation(
    op: OpSpec, *, topology: Topology, replica: int, bound_plan: BandCollectivePlan | None = None,
    ep_projections: dict[tuple[Hashable, ...], DirectedTransportProjection] | None = None,
) -> DirectedTransportProjection | None:
    """Bind one occurrence to its directed plan and required evaluated receipt."""
    try:
        entry = project_directed_transport_obligations(
            (op,), topology=topology, replica=replica, bound_plan=bound_plan, ep_projections=ep_projections,
        ).get(op.op_id)
    except (ModelingError, ValueError) as exc:
        raise ModelingError(f"transport_projection_failed:r{replica}:{op.op_id}:{exc}") from exc
    if entry is not None and entry["receipt"] is not None:
        return entry
    if op.link_bytes > 0.0 and op.family != "barrier":
        raise ModelingError(f"transport_obligation_missing:r{replica}:{op.op_id}")
    return None


def _slots_from_cache_abi(abi: CacheStateABI) -> tuple[StateSlotRef, ...]:
    """Project one ``CacheStateABI`` 1:1 into typed ``StateSlotRef`` pointer(s)."""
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
    if role in _RECOVER_STATE_ROLES:
        depth = max(1, int(abi.rollback_slots or abi.checkpoint_slots or 1))
        return (StateSlotRef(abi.producer_key, "recover_ssm_ring", abi.scope, abi.native_layer, abi.producer_key, "commit", depth),)
    slots = [StateSlotRef(abi.producer_key, "linear_conv_recurrent", abi.scope, abi.native_layer, abi.producer_key, "read_write")]
    has_replay_plane = any(plane.plane_id == "replay_records" for plane in abi.planes)
    if abi.rollback_slots > 0 or abi.checkpoint_slots > 0 or has_replay_plane:
        depth = max(1, int(abi.rollback_slots or abi.checkpoint_slots or 1))
        slots.append(StateSlotRef(
            f"{abi.producer_key}.recover_ssm", "recover_ssm_ring", abi.scope,
            abi.native_layer, abi.producer_key, "commit", depth,
        ))
    return tuple(slots)


def _layer_context_maps(
    ops: Sequence[OpSpec],
    scopes: dict[str, Literal["target", "draft", "vision", "diffusion"]],
    quant_plan: RuntimeQuantPlan,
) -> tuple[set[tuple[str, int]], dict[tuple[str, int], str], set[tuple[str, int]], set[tuple[str, int]]]:
    """Collect structural per-layer MoE, attention-kind, Engram/PLE, and RecoverSSM flags."""
    moe_layers: set[tuple[str, int]] = set()
    attn_style: dict[tuple[str, int], str] = {}
    engram_layers: set[tuple[str, int]] = set()
    recover_layers: set[tuple[str, int]] = set()
    lkey: tuple[str, int]
    for abi in quant_plan.all_cache_abis():
        lkey = (abi.scope, int(abi.native_layer))
        if abi.component_role in _ENGRAM_STATE_ROLES:
            engram_layers.add(lkey)
        elif abi.component_role in _MLA_STATE_ROLES:
            attn_style.setdefault(lkey, "mla")
        elif abi.component_role in _INDEX_STATE_ROLES:
            attn_style[lkey] = "dsa" if attn_style.get(lkey) in {"mla", "dsa"} else attn_style.get(lkey, "gqa")
        elif abi.component_role in _SWA_STATE_ROLES or (abi.window.present or abi.compression_ratio > 1):
            attn_style.setdefault(lkey, "swa")
        elif abi.component_role == "recurrent_state":
            attn_style.setdefault(lkey, "kda" if "kda" in abi.recipe_abi_id else "gdn")
    for op in ops:
        if op.layer < 0:
            continue
        lkey = (scopes[op.op_id], int(op.layer))
        block = op.execution.lowering.structure_block.text_or("")
        if block == "ffn" and (
            op.family in _MOE_SIGNAL_FAMILIES
            or op.execution.moe.expert_slot_weight_kind.present
            or op.execution.moe.routing_basis.present
        ):
            moe_layers.add(lkey)
        if op.family.startswith("engram_") or op.execution.token_work.table_id.present:
            engram_layers.add(lkey)
        if op.family == "recover_ssm" or op.execution.recurrent.recover_ssm.value_or(False):
            recover_layers.add(lkey)
        if op.family in _LINEAR_ATTN_FAMILIES:
            is_kda = op.family == "kda" or op.execution.recurrent.recurrent_attention_kind.text_or("") == "kda"
            attn_style[lkey] = "kda" if is_kda else attn_style.get(lkey, "gdn")
        elif op.family in _LATENT_ATTN_FAMILIES:
            attn_style[lkey] = "dsa" if op.family in {"dsa", "indexer", "lightning_indexer", "pooled_indexer"} else attn_style.get(lkey, "mla")
        elif op.family == "compressed_attention":
            attn_style.setdefault(lkey, "swa")
    return moe_layers, attn_style, engram_layers, recover_layers


def _classify_op_region(
    op: OpSpec,
    *,
    op_scope: Literal["target", "draft", "vision", "diffusion"],
    sibling_key: str,
    moe_layers: set[tuple[str, int]],
    attn_style: dict[tuple[str, int], str],
    engram_layers: set[tuple[str, int]],
) -> tuple[SemanticRegionKind, str, str]:
    """Return ``(region_kind, subgraph_kind, group_tag)`` for one single-source ``OpSpec``."""
    block = op.execution.lowering.structure_block.text_or("")
    role = op.execution.lowering.structure_role.text_or("")
    lkey = (op_scope, int(op.layer))
    style = attn_style.get(lkey, "gqa")
    is_collective = _is_collective_op(op)
    norm_sub = "hyper_connection" if op.family == "mhc" else ("attn_residual" if op.family == "attn_res_prefix" else "layernorm")

    if op_scope == "vision":
        return ("reshard_collective" if is_collective else "vision_projector", "mm_encoder_projector", "vision")
    if (
        op.family in _SPEC_CONTROL_FAMILIES
        or op.execution.recurrent.operation.text_or("") in _SPEC_COMMIT_STAGES
        or op.execution.speculation.ngram_speculator.present
    ):
        return "speculative_control", "spec_decode", "spec"
    if op_scope == "diffusion" and op.layer >= 0:
        if is_collective:
            return "reshard_collective", "dit_denoise_block", f"coll:{op.family}"
        if sibling_key and op.family in _LINEAR_PROJ_FAMILIES and role != "residual":
            return "linear_projection", "dit_denoise_block", sibling_key
        return "dit_denoise", "dit_denoise_block", block or "dit"
    if op.layer < 0:
        if is_collective:
            sub = "lm_head_sampler" if block == "logits" or "logits" in op.op_id else "vocab_parallel_embedding"
            return "reshard_collective", sub, f"coll:{op.family}"
        if op.family == "embedding":
            return "embedding_table", "vocab_parallel_embedding", "embed"
        if op.family in {"logits", "sampling", "tensor_select"}:
            return "embedding_table", "lm_head_sampler", "lm_head"
        return "norm_residual", "layernorm", "boundary"
    if op.family.startswith("engram_") or op.execution.token_work.table_id.present or (not block and lkey in engram_layers):
        return "embedding_table", "per_layer_embedding", "engram_ple"
    if block == "ffn" and lkey in moe_layers:
        if role == "residual" or op.family in _NORM_RESIDUAL_FAMILIES:
            return "norm_residual", norm_sub, "ffn_norm"
        return "moe_block", "routed_experts", "moe"
    if is_collective:
        sub = "mlp" if block == "ffn" else ("kda_linear_attn" if style == "kda" else ("gdn_linear_attn" if style == "gdn" else "gqa_attention"))
        return "reshard_collective", sub, f"coll:{op.family}"
    if role == "residual" or op.family in _NORM_RESIDUAL_FAMILIES:
        return "norm_residual", norm_sub, block or "norm"
    if op.family in _LINEAR_ATTN_FAMILIES or (block == "attention" and style in {"gdn", "kda"} and op.family not in _LINEAR_PROJ_FAMILIES and op.family != "quantize"):
        return "linear_attention", ("kda_linear_attn" if style == "kda" else "gdn_linear_attn"), "linear_attn"
    if op.family in _LATENT_ATTN_FAMILIES or (op.family in _SOFTMAX_ATTN_FAMILIES and style in {"mla", "dsa"}):
        return "latent_attention", ("dsa_attention" if style == "dsa" else "mla_attention"), "latent_attn"
    if op.family in _SOFTMAX_ATTN_FAMILIES:
        return "softmax_attention", ("swa_attention" if style == "swa" else "gqa_attention"), "softmax_attn"
    if op.family in _LINEAR_PROJ_FAMILIES:
        sub = "mlp" if block == "ffn" else (
            "mla_attention" if style in {"mla", "dsa"} else
            "kda_linear_attn" if style == "kda" else
            "gdn_linear_attn" if style == "gdn" else "gqa_attention"
        )
        return "linear_projection", sub, sibling_key or f"{block}:{op.family}"
    return "norm_residual", ("mlp" if block == "ffn" else "layernorm"), block or "elem"


def _topological_ops(ops: Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    """Preserve emission order when already topological; otherwise stable topo-sort."""
    by_id = {op.op_id: op for op in ops}
    seen: set[str] = set()
    already_topo = True
    for op in ops:
        if any(dep in by_id and dep not in seen for dep in op.deps):
            already_topo = False
            break
        seen.add(op.op_id)
    if already_topo:
        return tuple(ops)
    indeg = {op.op_id: sum(1 for dep in op.deps if dep in by_id) for op in ops}
    succs: dict[str, list[str]] = {op.op_id: [] for op in ops}
    for op in ops:
        for dep in op.deps:
            if dep in succs:
                succs[dep].append(op.op_id)
    ready = [op.op_id for op in ops if indeg[op.op_id] == 0]
    ordered: list[OpSpec] = []
    idx = 0
    while idx < len(ready):
        cur = ready[idx]
        idx += 1
        ordered.append(by_id[cur])
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(ordered) == len(ops):
        return tuple(ordered)
    present = {op.op_id for op in ordered}
    return tuple(ordered) + tuple(op for op in ops if op.op_id not in present)


def _unique_op_ids(op_ids: Iterable[str]) -> tuple[str, ...]:
    return tuple({op_id: None for op_id in op_ids})


def _is_recover_scope(scope: str) -> TypeGuard[Literal["target", "draft"]]:
    return scope in {"target", "draft"}


class _DraftRegion(TypedDict):
    scope: Literal["target", "draft", "vision", "diffusion"]
    stage: int
    layer: int
    kind: SemanticRegionKind
    subgraph_kind: str
    sibling_group_key: str
    ops: list[OpSpec]
    state_slots: list[StateSlotRef]


def _attach_state_slots(
    draft_regions: list[_DraftRegion],
    *,
    ops: Sequence[OpSpec],
    scopes: dict[str, Literal["target", "draft", "vision", "diffusion"]],
    quant_plan: RuntimeQuantPlan,
    stack_id: str,
    default_scope: Literal["target", "draft", "vision", "diffusion"],
    recover_layers: set[tuple[str, int]],
) -> None:
    """Bind ``StateSlotRef``s 1:1 from ``RuntimeQuantPlan`` or stateless DiT layer states."""
    by_scope_layer: dict[tuple[str, int], list[_DraftRegion]] = {}
    for entry in draft_regions:
        if entry["layer"] >= 0:
            by_scope_layer.setdefault((entry["scope"], entry["layer"]), []).append(entry)
    seen_slot_ids: set[str] = set()

    def _place_slot(slot: StateSlotRef) -> None:
        if slot.slot_id in seen_slot_ids:
            return
        candidates = by_scope_layer.get((slot.scope, slot.native_layer), ())
        if not candidates:
            return
        preferred = _SLOT_PREFERRED_REGIONS.get(slot.kind, ())
        target_reg = next(
            (reg for pref in preferred for reg in candidates if reg["kind"] == pref),
            candidates[0],
        )
        target_reg["state_slots"].append(slot)
        seen_slot_ids.add(slot.slot_id)

    is_diffusion = stack_id == "diffusion-native" or default_scope == "diffusion"
    if is_diffusion:
        for (reg_scope, layer_idx) in sorted(by_scope_layer):
            if reg_scope == "diffusion":
                _place_slot(StateSlotRef(
                    slot_id=f"diffusion.l{layer_idx}.stateless_dit",
                    kind="stateless_dit", scope="diffusion",
                    native_layer=layer_idx, cache_producer_key="",
                    state_action="none", rollback_depth=0,
                ))
        return
    for abi in quant_plan.all_cache_abis():
        for slot in _slots_from_cache_abi(abi):
            _place_slot(slot)
    for lkey in sorted(recover_layers):
        slot_scope, layer_idx = lkey
        if not _is_recover_scope(slot_scope):
            continue
        already = any(
            s.kind == "recover_ssm_ring"
            for reg in by_scope_layer.get(lkey, ())
            for s in reg["state_slots"]
        )
        if not already:
            prod_key = f"{slot_scope}.l{layer_idx}.recurrent_state"
            _place_slot(StateSlotRef(
                slot_id=f"{prod_key}.recover_ssm",
                kind="recover_ssm_ring", scope=slot_scope,
                native_layer=layer_idx, cache_producer_key=prod_key,
                state_action="commit", rollback_depth=1,
            ))


def _region_reshards(
    ops: Iterable[OpSpec],
    parallel: ParallelSpec,
    source_rank: int | None,
    *,
    unbound: Iterable[ReshardAction] = (),
) -> tuple[ReshardAction, ...]:
    reshards: list[ReshardAction] = list(unbound)
    for op in ops:
        if _is_collective_op(op):
            action = _reshard_for_collective_op(op, parallel, source_rank=source_rank)
            if action is not None and action.irreducible:
                reshards.append(action)
    return tuple(reshards)


def build_semantic_regions(
    ops: Sequence[OpSpec],
    *,
    parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan,
    stack_id: str = "",
    scope: Literal["target", "draft", "vision", "diffusion"] = "target",
    source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Project already-emitted ``OpSpec``s into acyclic single-source ``SemanticRegion``s.

    Never recomputes FLOPs or memory bytes: every region is a thin structural
    boundary over existing ``OpSpec.op_id``s, ``RuntimeQuantPlan`` ``CacheStateABI``
    pointers, sibling projection keys, 6-phase MoE tags, and ``derive_reshard`` actions.
    """
    if not isinstance(quant_plan, RuntimeQuantPlan):
        raise ModelingError(f"semantic_regions_quant_plan_required:{type(quant_plan).__name__}")
    if not ops:
        return ()
    from mindie_agent.sim.prediction.frontend.body import derive_sibling_group_keys
    from mindie_agent.sim.prediction.frontend.moe_slot_builders import derive_moe_phase_op_ids

    eff_scope: Literal["target", "draft", "vision", "diffusion"] = (
        "diffusion" if stack_id == "diffusion-native" else scope
    )
    ordered = _topological_ops(tuple(tag_parameter_op(op, scope=eff_scope) for op in ops))
    scopes = {op.op_id: _op_scope(op, default_scope=eff_scope) for op in ordered}
    sibling_keys = derive_sibling_group_keys(ordered)
    moe_layers, attn_style, engram_layers, recover_layers = _layer_context_maps(
        ordered, scopes, quant_plan,
    )
    draft_regions: list[_DraftRegion] = []
    op_to_reg: dict[str, int] = {}
    ancestors: list[set[int]] = []
    latest_by_key: dict[tuple[str, int, int, SemanticRegionKind, str, str], int] = {}
    for op in ordered:
        op_sc = scopes[op.op_id]
        sib_key = sibling_keys.get(op.op_id)
        if sib_key is None:
            sib_key = ""
        kind, sub_kind, gtag = _classify_op_region(
            op, op_scope=op_sc, sibling_key=sib_key,
            moe_layers=moe_layers, attn_style=attn_style, engram_layers=engram_layers,
        )
        pkey = (op_sc, int(op.stage), int(op.layer), kind, sub_kind, gtag)
        dep_regs = {op_to_reg[d] for d in op.deps if d in op_to_reg}
        cand = latest_by_key.get(pkey)
        if cand is not None and not any(cand in ancestors[dr] for dr in dep_regs if dr != cand):
            draft_regions[cand]["ops"].append(op)
            if sib_key and not draft_regions[cand]["sibling_group_key"]:
                draft_regions[cand]["sibling_group_key"] = sib_key
            op_to_reg[op.op_id] = cand
            added = {a for dr in dep_regs if dr != cand for a in ancestors[dr]} - ancestors[cand]
            if added:
                for anc_set in ancestors:
                    if cand in anc_set:
                        anc_set.update(added)
        else:
            r_idx = len(draft_regions)
            draft_regions.append({
                "scope": op_sc, "stage": max(0, int(op.stage)), "layer": int(op.layer),
                "kind": kind, "subgraph_kind": sub_kind,
                "sibling_group_key": sib_key if kind == "linear_projection" else "",
                "ops": [op], "state_slots": [],
            })
            op_to_reg[op.op_id] = r_idx
            new_anc = {r_idx}
            for dr in dep_regs:
                new_anc.update(ancestors[dr])
            ancestors.append(new_anc)
            latest_by_key[pkey] = r_idx

    _attach_state_slots(
        draft_regions, ops=ordered, scopes=scopes,
        quant_plan=quant_plan, stack_id=stack_id, default_scope=eff_scope,
        recover_layers=recover_layers,
    )
    all_consumed = {dep for op in ordered for dep in op.deps}
    external_consumers = {
        dep for op in ordered for dep in op.deps
        if dep in op_to_reg and op_to_reg[dep] != op_to_reg[op.op_id]
    }
    regions: list[SemanticRegion] = []
    for idx, entry in enumerate(draft_regions):
        r_ops: list[OpSpec] = entry["ops"]
        op_ids = tuple(op.op_id for op in r_ops)
        op_id_set = set(op_ids)
        entry_ids = _unique_op_ids(dep for op in r_ops for dep in op.deps if dep not in op_id_set)
        exit_ids = _unique_op_ids(
            op.op_id for op in r_ops if op.op_id in external_consumers or op.op_id not in all_consumed
        ) or (op_ids[-1],)
        reshards = _region_reshards(r_ops, parallel, source_rank)
        moe_phases = derive_moe_phase_op_ids(r_ops) if entry["kind"] == "moe_block" else ()
        layer_tag = f"l{entry['layer']}" if entry["layer"] >= 0 else "boundary"
        regions.append(SemanticRegion(
            region_id=f"{entry['scope']}:s{entry['stage']}.{layer_tag}.{entry['kind']}#{idx}",
            kind=entry["kind"], subgraph_kind=entry["subgraph_kind"], scope=entry["scope"],
            stage=entry["stage"], layer=entry["layer"], op_ids=op_ids, entry_op_ids=entry_ids,
            exit_op_ids=exit_ids, sibling_group_key=entry["sibling_group_key"],
            state_slots=tuple(entry["state_slots"]), irreducible_reshards=reshards,
            moe_phase_op_ids=moe_phases,
        ))
    return tuple(regions)


def _iter_mask_bits(mask: int) -> list[int]:
    """Return set bit indices of ``mask`` in strictly ascending order."""
    indices: list[int] = []
    while mask:
        lsb = mask & -mask
        indices.append(lsb.bit_length() - 1)
        mask ^= lsb
    return indices


def _reattach_region_reachability(
    ordered: Sequence[OpSpec],
    succs: Mapping[str, list[str]],
    op_to_reg: Mapping[str, int],
    n_regs: int,
) -> tuple[dict[str, int], dict[str, int], list[int]]:
    """Compute bitmask op-level ancestor/descendant regions and transitive region ancestors."""
    def _propagate(ops_seq: Iterable[OpSpec], neighbors: Mapping[str, Sequence[str]]) -> dict[str, int]:
        masks: dict[str, int] = {}
        for op in ops_seq:
            mask = 0
            for nbr in neighbors[op.op_id]:
                reg = op_to_reg.get(nbr)
                if reg is not None:
                    mask |= 1 << reg
                nbr_mask = masks.get(nbr)
                if nbr_mask:
                    mask |= nbr_mask
            masks[op.op_id] = mask
        return masks

    op_anc = _propagate(ordered, {op.op_id: op.deps for op in ordered})
    op_desc = _propagate(reversed(ordered), {op.op_id: succs[op.op_id] for op in ordered})
    reg_preds: list[int] = [0] * n_regs
    for op in ordered:
        r_idx = op_to_reg.get(op.op_id)
        if r_idx is not None:
            reg_preds[r_idx] |= op_anc[op.op_id] & ~(1 << r_idx)
    reg_anc: list[int] = [0] * n_regs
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
    op: OpSpec,
    kept_pairs: Sequence[tuple[SemanticRegion, list[str]]],
    removed_to_kept: Mapping[str, int],
    dep_regs: set[int],
    succ_regs: set[int],
    in_regs: int,
    out_regs: int,
) -> list[int]:
    """Rank enclosing candidate regions for one newly inserted op."""
    stage = max(0, int(op.stage))
    layer = int(op.layer)
    want_kind: SemanticRegionKind = "reshard_collective" if _is_collective_op(op) else "norm_residual"
    ordered_cands: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < len(kept_pairs) and idx not in seen:
            seen.add(idx)
            ordered_cands.append(idx)

    for idx in _iter_mask_bits(in_regs & out_regs):
        _add(idx)
    fusion = op.execution.fusion
    boundary = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    sources = boundary.value.replaced_occurrences if boundary.present else fusion.fusion_semantic_ids
    for src_id in sources:
        if src_id in removed_to_kept:
            r_idx = removed_to_kept[src_id]
            reg = kept_pairs[r_idx][0]
            if reg.stage == stage and reg.layer == layer:
                _add(r_idx)
    same_layer_neighbors = [
        idx for idx in (*sorted(dep_regs), *sorted(succ_regs))
        if kept_pairs[idx][0].stage == stage and kept_pairs[idx][0].layer == layer
    ]
    for idx in same_layer_neighbors:
        if kept_pairs[idx][0].kind == want_kind:
            _add(idx)
    for idx in same_layer_neighbors:
        _add(idx)
    for idx in range(len(kept_pairs) - 1, -1, -1):
        reg = kept_pairs[idx][0]
        if reg.stage == stage and reg.layer == layer:
            _add(idx)
    return ordered_cands


def _can_attach_acyclic(
    cand: int,
    in_regs: int,
    out_regs: int,
    reg_anc: Sequence[int],
) -> bool:
    cand_bit = 1 << cand
    other_in = in_regs & ~cand_bit
    other_out = out_regs & ~cand_bit
    if other_in & other_out:
        return False
    if reg_anc[cand] & other_out:
        return False
    forbidden = cand_bit | other_out
    return not any(reg_anc[r_in] & forbidden for r_in in _iter_mask_bits(other_in))


def _attach_new_ops_acyclic(
    kept_pairs: list[tuple[SemanticRegion, list[str]]],
    op_to_reg: dict[str, int],
    removed_to_kept: Mapping[str, int],
    ordered: Sequence[OpSpec],
    new_ops: Sequence[OpSpec],
    default_scope: Literal["target", "draft", "vision", "diffusion"],
) -> None:
    """Attach newly inserted lowering ops into enclosing acyclic regions (or standalone ones)."""
    succs: dict[str, list[str]] = {op.op_id: [] for op in ordered}
    for op in ordered:
        for dep in op.deps:
            if dep in succs:
                succs[dep].append(op.op_id)
    op_anc, op_desc, reg_anc = _reattach_region_reachability(
        ordered, succs, op_to_reg, len(kept_pairs),
    )
    unattached = {op.op_id for op in new_ops}
    used_ids = {reg.region_id for reg, _ in kept_pairs}
    for op in new_ops:
        in_regs = op_anc[op.op_id]
        out_regs = op_desc[op.op_id]
        dep_regs = {op_to_reg[d] for d in op.deps if d in op_to_reg}
        succ_regs = {op_to_reg[s] for s in succs[op.op_id] if s in op_to_reg}
        chosen: int | None = None
        for cand in _reattach_candidate_regions(
            op, kept_pairs, removed_to_kept, dep_regs, succ_regs, in_regs, out_regs,
        ):
            if _can_attach_acyclic(cand, in_regs, out_regs, reg_anc):
                chosen = cand
                break
        if chosen is None:
            chosen = len(kept_pairs)
            r_kind: SemanticRegionKind = "reshard_collective" if _is_collective_op(op) else "norm_residual"
            stage = max(0, int(op.stage))
            layer_tag = f"l{int(op.layer)}" if int(op.layer) >= 0 else "boundary"
            rid = f"{default_scope}:s{stage}.{layer_tag}.{r_kind}#reattach_{chosen}"
            while rid in used_ids:
                rid += "_x"
            used_ids.add(rid)
            kept_pairs.append((
                SemanticRegion(
                    region_id=rid, kind=r_kind, subgraph_kind="layernorm", scope=default_scope,
                    stage=stage, layer=int(op.layer), op_ids=(op.op_id,),
                    entry_op_ids=(), exit_op_ids=(op.op_id,),
                ),
                [],
            ))
            reg_anc.append(1 << chosen)
        kept_pairs[chosen][1].append(op.op_id)
        op_to_reg[op.op_id] = chosen
        unattached.discard(op.op_id)
        chosen_bit = 1 << chosen
        chosen_anc = reg_anc[chosen]
        for r_in in _iter_mask_bits(in_regs & ~chosen_bit):
            chosen_anc |= reg_anc[r_in]
        reg_anc[chosen] = chosen_anc
        trigger = out_regs | chosen_bit
        for r_idx in range(len(reg_anc)):
            if reg_anc[r_idx] & trigger:
                reg_anc[r_idx] |= chosen_anc
        stack = [nxt for nxt in succs[op.op_id] if nxt in unattached]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            op_anc[cur] |= chosen_bit
            stack.extend(nxt for nxt in succs[cur] if nxt in unattached and nxt not in visited)


def _reattach_semantic_regions(
    regions: tuple[SemanticRegion, ...],
    ops: tuple[OpSpec, ...],
    *,
    parallel: ParallelSpec | None = None,
    source_rank: int | None = None,
) -> tuple[SemanticRegion, ...]:
    """Keep region ``op_ids``, boundaries, and bound reshards 1:1 grounded after lowering/attachment."""
    if not regions:
        return ()
    present = {op.op_id for op in ops}
    region_ids = {oid for r in regions for oid in r.op_ids}
    if region_ids == present and parallel is None:
        return regions
    if region_ids == present and parallel is not None:
        op_by_id = {op.op_id: op for op in ops}
        updated: list[SemanticRegion] = []
        changed = False
        for reg in regions:
            next_reshards = _region_reshards(
                (op_by_id[oid] for oid in reg.op_ids), parallel, source_rank,
                unbound=(a for a in reg.irreducible_reshards if not a.op_id),
            )
            if next_reshards != reg.irreducible_reshards:
                changed = True
                updated.append(replace(reg, irreducible_reshards=next_reshards))
            else:
                updated.append(reg)
        return tuple(updated) if changed else regions
    ordered = _topological_ops(ops)
    op_by_id = {op.op_id: op for op in ordered}
    order_index = {op.op_id: idx for idx, op in enumerate(ordered)}
    kept_pairs: list[tuple[SemanticRegion, list[str]]] = []
    op_to_reg: dict[str, int] = {}
    removed_to_kept: dict[str, int] = {}
    for reg in regions:
        surviving = [oid for oid in reg.op_ids if oid in present]
        if not surviving:
            continue
        r_idx = len(kept_pairs)
        kept_pairs.append((reg, surviving))
        for oid in surviving:
            op_to_reg[oid] = r_idx
        for oid in reg.op_ids:
            if oid not in present:
                removed_to_kept[oid] = r_idx
    new_ops = [op for op in ordered if op.op_id not in op_to_reg]
    if new_ops:
        default_scope = regions[0].scope
        _attach_new_ops_acyclic(
            kept_pairs, op_to_reg, removed_to_kept, ordered, new_ops, default_scope,
        )
    all_consumed = {dep for op in ordered for dep in op.deps}
    ext_used = {
        dep for op in ordered
        for dep in op.deps
        if dep in op_to_reg and op_to_reg[dep] != op_to_reg.get(op.op_id)
    }
    rebuilt: list[SemanticRegion] = []
    for reg, member_list in kept_pairs:
        surviving_ids = tuple(sorted(_unique_op_ids(member_list), key=order_index.__getitem__))
        s_set = set(surviving_ids)
        entry_ids = _unique_op_ids(dep for oid in surviving_ids for dep in op_by_id[oid].deps if dep not in s_set)
        exit_ids = _unique_op_ids(oid for oid in surviving_ids if oid in ext_used or oid not in all_consumed) or (surviving_ids[-1],)
        moe_phases = tuple(
            (phase, tuple(oid for oid in oids if oid in s_set))
            for phase, oids in reg.moe_phase_op_ids
        )
        moe_phases = tuple((phase, oids) for phase, oids in moe_phases if oids)
        if parallel is not None:
            reshards = _region_reshards(
                (op_by_id[oid] for oid in surviving_ids), parallel, source_rank,
                unbound=(a for a in reg.irreducible_reshards if not a.op_id),
            )
        else:
            reshards = tuple(
                action for action in reg.irreducible_reshards
                if (not action.op_id) or (action.op_id in s_set)
            )
        rebuilt.append(replace(
            reg, op_ids=surviving_ids, entry_op_ids=entry_ids, exit_op_ids=exit_ids,
            irreducible_reshards=reshards, moe_phase_op_ids=moe_phases,
        ))
    return tuple(rebuilt)


def _ports_for_work(work: IterationWork) -> PortSet:
    """Typed boundary ports for one executable model program.

    A barrier has readiness but no tensor payload: it gets an event port only.
    A tensor port uses that boundary's declared input/output format. If the
    operator does not declare one, the port keeps an empty dtype explicitly
    rather than substituting the model activation dtype.
    """
    consumed = {dep for op in work.ops for dep in op.deps}
    tensor_in: list[TensorPortSpec] = []
    tensor_out: list[TensorPortSpec] = []
    state_out: list[StatePortSpec] = []
    event_in: list[EventPortSpec] = []
    event_out: list[EventPortSpec] = []
    for op in work.ops:
        payload = op.family != "barrier"
        abi = op.precision_abi
        input_dtype = (
            op.quant.input_format.text_or("")
            or (op.quant.activation_format.value.value if op.quant.activation_format.present else "")
            or (abi.value.input_dtype if abi.present else "")
            or (op.quant.input_dtype.value.value if op.quant.input_dtype.present else "")
        )
        output_dtype = (
            op.quant.output_format.text_or("")
            or (op.quant.output_dtype.value.value if op.quant.output_dtype.present else "")
            or (abi.value.output_dtype if abi.present else "")

        )
        if not op.deps:
            if payload:
                tensor_in.append(TensorPortSpec(
                    name="input." + op.op_id, direction="in",
                    representation=op.recipe or op.family, dtype=input_dtype,
                    scope="cohort", readiness="external"))
            event_in.append(EventPortSpec(
                name="ready." + op.op_id, direction="in", event="ready",
                scope="cohort", readiness="external"))
        if op.op_id not in consumed and op.family not in {
                "barrier", "sampling", "acceptance", "token_commit"}:
            tensor_out.append(TensorPortSpec(
                name="output." + op.op_id, direction="out",
                representation=op.recipe or op.family, dtype=output_dtype,
                scope="request", readiness="producer_complete"))
            event_out.append(EventPortSpec(
                name="complete." + op.op_id, direction="out", event="complete",
                scope="request", readiness="producer_complete"))
        if op.family == "token_commit":
            event_out.append(EventPortSpec(
                name="commit." + op.op_id, direction="out", event="commit",
                scope="request", readiness="producer_complete"))
        elif op.family in {"sampling", "acceptance"}:
            event_out.append(EventPortSpec(
                name=("sample." if op.family == "sampling" else "accept.") + op.op_id,
                direction="out", event="complete", scope="request",
                readiness="producer_complete"))
    if any(op.family == "token_commit" for op in work.ops):
        state_out.append(StatePortSpec(
            name="state.token_committed", direction="out",
            representation="token_position", scope="request",
            readiness="producer_complete"))
    return PortSet(
        tensor_in=tuple(tensor_in), tensor_out=tuple(tensor_out),
        state_out=tuple(state_out), event_in=tuple(event_in),
        event_out=tuple(event_out),
    )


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
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _elem_span_bytes(lo_el: int, hi_el: int, elem_bits: int) -> tuple[int, int]:
    return (lo_el * elem_bits) // _BITS_PER_BYTE, (hi_el * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE


def _byte_intervals_for_2d_view(
    shape: tuple[int, int],
    strides: tuple[int, int],
    offset: int,
    elem_bits: int,
) -> tuple[tuple[int, int], ...]:
    """Compute exact sorted half-open byte intervals addressed by an affine 2D tensor view."""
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
    value: LoweringValue,
    outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> tuple[LoweringValue, int]:
    """Chase ``alias_of`` links to the canonical materialized backing descriptor."""
    cur = value
    layout = cur.get("layout")
    total_offset = _field_int(layout.get("offset", 0) or 0) if _mapping(layout) and layout else 0
    seen: set[str] = set()
    while True:
        alias = str(cur.get("alias_of") or "").strip()
        if not alias or alias in seen:
            break
        seen.add(alias)
        target_prod, _, target_out = alias.partition(".")
        candidates = outputs_by_id.get(target_prod) or outputs_by_id.get(alias) or ()
        if not candidates:
            break
        nxt = next(
            (cand for cand in candidates if target_out and str(cand.get("output") or "") == target_out),
            candidates[0],
        )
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
    *,
    role: Literal["a", "b"],
    alloc_id: str,
    version: int,
    shape: tuple[int, int],
    strides: tuple[int, ...],
    offset: int,
    dtype: str,
    elem_bits: int,
    layout_kind: str,
    byte_intervals: tuple[tuple[int, int], ...],
    backing_kind: str,
    k_injective_map: bool,
    broadcast: bool,
    producer: str,
    port: str,
    quant: str = "",
) -> _ContractionBinding:
    tv_strides = (strides[0], strides[1]) if len(strides) == _MATRIX_2D_RANK else (shape[1], 1)
    tv = TensorValue(
        producer=producer,
        dtype=parse_dtype_code(dtype),
        layout=TensorLayout(shape, tv_strides, offset, shape),
        output=port,
        quant=quant,
        layout_kind=parse_operand_layout_kind(layout_kind),
        storage=alloc_id,
        state_version=Slot.of(version),
    )
    return {
        "role": role, "allocation_id": alloc_id, "version": version, "shape": shape, "strides": strides,
        "offset": offset, "dtype": dtype, "elem_bits": elem_bits, "layout_kind": layout_kind,
        "byte_intervals": byte_intervals, "tensor_value": tv, "backing_kind": backing_kind,
        "k_injective_map": k_injective_map, "broadcast": broadcast, "producer": producer, "port": port,
    }


def _bind_explicit_contraction_port(
    port: TensorGeometry,
    *,
    op_id: str,
    role: Literal["a", "b"],
    expected_shape: tuple[int, int],
    abi_dtype: str,
    outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding:
    """Bind one explicitly declared contraction port without fabricating unproven backings."""
    raw_prod = port.producer.value.value if port.producer.present else ""
    raw_port_name = port.producer_port.value.value if port.producer_port.present else port.port.value
    raw_version = port.data_version.value_or(0)
    version = raw_version if isinstance(raw_version, int) and raw_version >= 0 else 0
    declared_dtype = abi_dtype
    if port.dtype.present:
        declared_dtype = port.dtype.value.value
    dtype = _require_port_dtype(declared_dtype, f"contraction_operand_dtype_required:{op_id}:{role}")
    elem_bits = _elem_bits_for_dtype(dtype)
    layout = port.layout.value_or(TensorLayoutDeclaration())
    raw_shape = port.shape.value_or(layout.shape.value_or(()))
    shape_2d = (raw_shape[0], raw_shape[1]) if len(raw_shape) == _MATRIX_2D_RANK else expected_shape
    explicit_strides = (layout.strides[0], layout.strides[1]) if len(layout.strides) == _MATRIX_2D_RANK else None
    offset = layout.offset
    layout_kind = layout.format or "strided"
    alloc_id = ""
    backing_kind = ""
    if raw_prod and raw_prod in outputs_by_id:
        candidates = outputs_by_id[raw_prod]
        matched = next(
            (cand for cand in candidates if raw_port_name and str(cand.get("output") or "") == raw_port_name),
            candidates[0],
        )
        root, chased_off = _chase_value_alias(matched, outputs_by_id)
        root_storage = str(root.get("storage") or "").strip()
        root_prod = str(root.get("producer") or raw_prod).strip()
        root_out = str(root.get("output") or raw_port_name or "out").strip()
        alloc_id = root_storage or f"act:{root_prod}:{root_out}"
        backing_kind = "activation_producer"
        offset += chased_off
        matched_layout = matched.get("layout")
        if explicit_strides is None and _mapping(matched_layout):
            m_strides = matched_layout.get("strides")
            if _array(m_strides) and len(m_strides) == _MATRIX_2D_RANK:
                explicit_strides = (_field_int(m_strides[0]), _field_int(m_strides[1]))
        root_version = root.get("state_version")
        if type(root_version) is int:
            version = max(0, root_version)
    eff_strides = explicit_strides if explicit_strides is not None else (
        (shape_2d[1], 1) if layout_kind == "strided" else ()
    )
    if eff_strides:
        byte_intervals = _byte_intervals_for_2d_view(shape_2d, eff_strides, offset, elem_bits)
    else:
        span_b = (shape_2d[0] * shape_2d[1] * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE
        base_b = (offset * elem_bits) // _BITS_PER_BYTE
        byte_intervals = ((base_b, base_b + span_b),) if span_b > 0 else ()
    return _make_contraction_binding(
        role=role, alloc_id=alloc_id, version=version, shape=shape_2d, strides=eff_strides,
        offset=offset, dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind,
        byte_intervals=byte_intervals, backing_kind=backing_kind, k_injective_map=False,
        broadcast=any(stride == 0 for stride in eff_strides), producer=raw_prod, port=raw_port_name or role,
    )


def _classify_weight_layout(
    raw_layout: str,
    *,
    wt_dtype: str,
    n: int,
    k: int,
    bits_b: int,
    weight_bytes: float,
) -> tuple[OperandLayoutKind, tuple[int, ...], tuple[int, int] | None, bool]:
    """Return ``(layout_kind, strides, block_shape, k_injective_map)`` for placed checkpoint weights."""
    has_full_bytes = weight_bytes * _BITS_PER_BYTE >= n * k * bits_b
    tok = str(raw_layout or "").strip().lower().replace("-", "_")
    wt_tok = str(wt_dtype or "").strip().lower().replace("-", "_")
    if tok in _KNOWN_STRIDED_LAYOUTS and wt_tok not in _KNOWN_PACKED_SUBBYTE_LAYOUTS:
        return "strided", (k, 1), None, has_full_bytes
    if any(tok.startswith(prefix) for prefix in _KNOWN_NZ_LAYOUT_PREFIXES):
        c0 = _FRACTAL_NZ_C0_BY_BITS.get(bits_b, _FRACTAL_NZ_M0)
        if "_c0_" in tok:
            tail = tok.rsplit("_c0_", 1)[-1]
            if tail.isdigit() and int(tail) > 0:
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


def _bind_activation_from_producer(
    op: OpSpec,
    *,
    m: int,
    k: int,
    act_dtype: str,
    ops_by_id: Mapping[str, OpSpec],
    outputs_by_id: Mapping[str, tuple[LoweringValue, ...]],
) -> _ContractionBinding | None:
    """Resolve contraction operand A from an actual upstream materialized producer ``TensorValue``."""
    from mindie_agent.sim.prediction.values.uses import producer_input_values

    in_vals = producer_input_values(op, outputs_by_id=outputs_by_id)
    act_val = next((v for v in in_vals if v.get("role") == "activation"), None)
    if act_val is None:
        return None
    prod_id = str(act_val.get("producer") or "").strip()
    if not prod_id or prod_id not in ops_by_id:
        return None
    root, chased_off = _chase_value_alias(act_val, outputs_by_id)
    root_storage = str(root.get("storage") or "").strip()
    root_prod = str(root.get("producer") or prod_id).strip()
    root_out = str(root.get("output") or act_val.get("output") or "output").strip()
    alloc_id = root_storage or f"act:{root_prod}:{root_out}"
    ver_raw = root.get("state_version")
    version = int(ver_raw) if (type(ver_raw) is int and ver_raw >= 0) else 0
    dtype = _require_port_dtype(
        act_val.get("dtype") or act_dtype, f"contraction_operand_dtype_required:{op.op_id}:a",
    )
    elem_bits = _elem_bits_for_dtype(dtype)
    layout = act_val.get("layout")
    raw_strides = layout.get("strides") if _mapping(layout) else None
    layout_kind = str(act_val.get("layout_kind") or "strided").strip().lower() or "strided"
    strides: tuple[int, int] | tuple[()]
    if (
        _array(raw_strides)
        and len(raw_strides) == _MATRIX_2D_RANK
        and all(type(s) is int for s in raw_strides)
        and _lowering_layout_shape_matches(layout, m, k)
    ):
        strides = (_field_int(raw_strides[0]), _field_int(raw_strides[1]))
    elif layout_kind == "strided":
        strides = (k, 1)
    else:
        strides = ()
    byte_intervals = (
        _byte_intervals_for_2d_view((m, k), strides, chased_off, elem_bits)
        if strides
        else ((((chased_off * elem_bits) // _BITS_PER_BYTE), ((chased_off + m * k) * elem_bits + _BITS_PER_BYTE - 1) // _BITS_PER_BYTE),)
    )
    return _make_contraction_binding(
        role="a", alloc_id=alloc_id, version=version, shape=(m, k), strides=strides,
        offset=chased_off, dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind,
        byte_intervals=byte_intervals, backing_kind="activation_producer",
        k_injective_map=layout_kind == "strided", broadcast=False, producer=root_prod, port=root_out,
    )


def _bind_placed_checkpoint_weight(
    op: OpSpec,
    *,
    n: int,
    k: int,
    wt_dtype: str,
    op_scope: str,
    quant_plan: RuntimeQuantPlan | None,
) -> _ContractionBinding | None:
    """Resolve contraction operand B from a placed checkpoint weight backing."""
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    weight_bytes = float(op.quant.packed_weight_bytes.value_or(0)) or operands.weight_bytes.value_or(0.0)
    explicit_wid = ""
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    if backing.allocation_id.present:
        explicit_wid = backing.allocation_id.value.value
    cat = domain_id_text(matrix.quant_category)
    p_abi = op.precision_abi.value if op.precision_abi.present else None
    has_quant_plan = isinstance(quant_plan, RuntimeQuantPlan)
    has_catalog_placement = bool(
        explicit_wid
        or (
            cat
            and weight_bytes > 0.0
            and (
                has_quant_plan
                or (isinstance(p_abi, TensorPrecisionABI) and bool(p_abi.weight_dtype))
            )
        )
    )
    if not has_catalog_placement or weight_bytes <= 0.0:
        return None
    problem = matrix.catlass_problem
    raw_base = problem.value.b_base_byte.value_or(0) if problem.present else 0
    raw_ver = problem.value.b_version.value_or(0) if problem.present else 0
    base_byte = raw_base if type(raw_base) is int and raw_base >= 0 else 0
    version = raw_ver if type(raw_ver) is int and raw_ver > 0 else backing.weight_tensor_version.value_or(
        backing.tensor_version.value_or(0),
    )
    alloc_id = explicit_wid or f"weight:{op_scope}:l{int(op.layer)}:{cat}:{op.op_id}"
    dtype = _require_port_dtype(wt_dtype, f"contraction_operand_dtype_required:{op.op_id}:b")
    elem_bits = _elem_bits_for_dtype(dtype)
    raw_layout = str(
        (p_abi.weight_layout if isinstance(p_abi, TensorPrecisionABI) and p_abi.weight_layout else "")
        or backing.weight_representation.text_or("")
        or op.layout
        or "strided"
    )
    layout_kind, strides, block_shape, k_injective_map = _classify_weight_layout(
        raw_layout, wt_dtype=dtype, n=n, k=k, bits_b=elem_bits, weight_bytes=weight_bytes,
    )
    span_bytes = int(math.ceil(weight_bytes - _CEIL_EPS))
    byte_intervals = ((base_byte, base_byte + span_bytes),) if span_bytes > 0 else ()
    offset_elems = (base_byte * _BITS_PER_BYTE) // elem_bits if elem_bits > 0 else 0
    binding = _make_contraction_binding(
        role="b", alloc_id=alloc_id, version=version, shape=(n, k), strides=strides,
        offset=offset_elems, dtype=dtype, elem_bits=elem_bits, layout_kind=layout_kind,
        byte_intervals=byte_intervals, backing_kind="checkpoint_weight",
        k_injective_map=k_injective_map, broadcast=False, producer="", port="weight", quant=cat,
    )
    if op.execution.lowering.linear_role.present:
        binding["linear_role"] = op.execution.lowering.linear_role.value.value
    if op.execution.token_work.parameter_id.present:
        binding["parameter_id"] = op.execution.token_work.parameter_id.value.value
    if block_shape is not None:
        binding["block_shape"] = block_shape
    return binding


def bind_contraction_operands(
    ops: Sequence[OpSpec],
    *,
    quant_plan: RuntimeQuantPlan | None = None,
    scope: Literal["target", "draft", "vision", "diffusion"] = "target",
) -> dict[str, tuple[_ContractionBinding, _ContractionBinding]]:
    """Join producer ``TensorValue`` views and placed checkpoint weights onto contraction operands.

    Pure read-only projection: never mutates ``OpSpec``s or shipping structure hashes.
    """
    from mindie_agent.sim.prediction.values.typed import produced_values

    if not ops:
        return {}
    ops = tuple(tag_parameter_op(op, scope=scope) for op in ops)
    ops_by_id = {op.op_id: op for op in ops}
    outputs_by_id: dict[str, tuple[LoweringValue, ...]] = {
        op.op_id: tuple(produced_values(op)) for op in ops
    }
    bindings: dict[str, tuple[_ContractionBinding, _ContractionBinding]] = {}
    for op in ops:
        if op.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        shape = op.local_shape
        if len(shape) != _GEMM_SHAPE_RANK:
            continue
        m, n, k = (int(shape[0]), int(shape[1]), int(shape[2]))
        if m <= 0 or n <= 0 or k <= 0 or op.execution.lowering.matrix_groups.value_or(1) != 1:
            continue
        p_abi = op.precision_abi.value if op.precision_abi.present else None
        act_dt = str(
            (p_abi.input_dtype if isinstance(p_abi, TensorPrecisionABI) else "")
            or (op.quant.activation_format.value.value if op.quant.activation_format.present else "")
            or op.quant.input_format.text_or("") or op.dtype
        )
        wt_dt = str(
            (p_abi.weight_dtype if isinstance(p_abi, TensorPrecisionABI) else "")
            or op.quant.weight_format.text_or("")
            or (op.quant.weight_dtype.value.value if op.quant.weight_dtype.present else "") or op.dtype
        )
        explicit_ports = op.ports.tensor_inputs or op.ports.input_port_versions
        if len(explicit_ports) >= _PAIR_LEN:
            bind_a = _bind_explicit_contraction_port(
                explicit_ports[0], op_id=op.op_id, role="a", expected_shape=(m, k),
                abi_dtype=act_dt, outputs_by_id=outputs_by_id,
            )
            bind_b = _bind_explicit_contraction_port(
                explicit_ports[1], op_id=op.op_id, role="b", expected_shape=(n, k),
                abi_dtype=wt_dt, outputs_by_id=outputs_by_id,
            )
            bindings[op.op_id] = (bind_a, bind_b)
            continue
        op_sc = _op_scope(op, default_scope=scope)
        bind_a_opt = _bind_activation_from_producer(
            op, m=m, k=k, act_dtype=act_dt, ops_by_id=ops_by_id, outputs_by_id=outputs_by_id,
        )
        bind_b_opt = _bind_placed_checkpoint_weight(
            op, n=n, k=k, wt_dtype=wt_dt, op_scope=op_sc, quant_plan=quant_plan,
        )
        if bind_a_opt is not None and bind_b_opt is not None:
            bindings[op.op_id] = (bind_a_opt, bind_b_opt)
    return bindings


def program_attached_to(
    program: ModelProgram,
    ops: Iterable[OpSpec],
    *,
    parallel: ParallelSpec | None = None,
    source_rank: int | None = None,
) -> ModelProgram:
    """Reattach one program to its final cohort-bound operator occurrences."""
    work = replace(program.work, ops=tuple(ops))
    counts = Counter(op.family for op in work.ops)
    triggers = tuple((family, counts[family], _TRIGGERS[family])
                     for family in sorted(SERVICE_FAMILIES) if counts[family])
    return replace(
        program,
        work=work,
        ports=_ports_for_work(work),
        triggers=triggers,
        semantic_regions=_reattach_semantic_regions(
            program.semantic_regions, work.ops, parallel=parallel, source_rank=source_rank,
        ),
    )


class _ProgramTrigger(TypedDict):
    family: str
    occurrences: int
    trigger: str


class _ModelProgramRecord(TypedDict):
    assembly: str
    layer_scope: str
    valid_tokens: int
    padded_tokens: int
    mode: str
    graph_bucket: int | None
    replay_scope: str
    ports: PlainJsonValue
    unbound_tensor_ports: list[str]
    triggers: list[_ProgramTrigger]
    ops: NotRequired[list[dict[str, PlainJsonValue]]]


@dataclass(frozen=True)
class ModelProgram:
    """Executable model work plus its typed ports, triggers, and semantic regions.

    ``work`` stays the same ``IterationWork`` consumed by ``Execution.add``;
    the ports, triggers, and semantic regions describe assembly only and never
    add device work.
    """

    work: IterationWork
    ports: PortSet
    triggers: tuple[tuple[str, int, str], ...]
    assembly: str
    layer_scope: str
    semantic_regions: tuple[SemanticRegion, ...] = ()

    def _program_scope(self) -> Literal["target", "draft", "vision", "diffusion"]:
        return "diffusion" if any(reg.scope == "diffusion" for reg in self.semantic_regions) else "target"

    def contraction_operands(
        self,
        *,
        quant_plan: RuntimeQuantPlan | None = None,
    ) -> dict[str, tuple[_ContractionBinding, _ContractionBinding]]:
        """Project physical contraction operand bindings without mutating ``work.ops``."""
        return bind_contraction_operands(self.work.ops, quant_plan=quant_plan, scope=self._program_scope())

    def semantic_region_graph(self, *, graph_id: str = "model_program") -> SemanticRegionGraph:
        """Assemble the validated acyclic ``SemanticRegionGraph`` for this program."""
        slots: list[StateSlotRef] = []
        seen: set[str] = set()
        for reg in self.semantic_regions:
            for slot in reg.state_slots:
                if slot.slot_id not in seen:
                    seen.add(slot.slot_id)
                    slots.append(slot)
        return SemanticRegionGraph(
            graph_id=graph_id,
            scope=self._program_scope(),
            regions=self.semantic_regions,
            state_slots=tuple(slots),
        )

    def to_dict(self, *, include_ops: bool = False) -> _ModelProgramRecord:
        record: _ModelProgramRecord = {
            "assembly": self.assembly,
            "layer_scope": self.layer_scope,
            "valid_tokens": self.work.valid_tokens,
            "padded_tokens": self.work.padded_tokens,
            "mode": self.work.mode,
            "graph_bucket": self.work.graph_bucket.value if self.work.graph_bucket.present else None,
            "replay_scope": self.work.replay_scope,
            "ports": plain_json_value(project_json(self.ports.to_dict())),
            "unbound_tensor_ports": [
                port.name for port in (*self.ports.tensor_in, *self.ports.tensor_out)
                if not port.dtype],
            "triggers": [
                {"family": family, "occurrences": count, "trigger": trigger}
                for family, count, trigger in self.triggers
            ],
        }
        if include_ops:
            record["ops"] = [
                {key: plain_json_value(value) for key, value in op.to_dict().items()}
                for op in self.work.ops
            ]
        return record
