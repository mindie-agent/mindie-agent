# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed ports, precision, sharding, and capture declarations for operator occurrences"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import op_enums
from .affine_legalize import AffinePortRealization
from .bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    LayerQuantBinding,
    _cache_canonical_defaults,
)
from .cache_abi import KvChannelQuantization
from .domain_types import AxisName, CommunicatorId, NodeId, OpFamilyId, PortName, ResourceKey
from .feature_plan import CaptureSegmentKey, QuantizedCommPolicy
from .linear_sharding import QuantFormatSpec
from .op_contract_fields import CollectiveKind as CollectiveKind
from .op_contract_fields import OpShardingFields
from .op_domain_contracts import (
    IntSpan,
    MatrixEpilogueContract,
    MoeTransportGeometry,
    PeerTrafficCell,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from .op_extended_contracts import StructureExecutionDeclaration
from .total_values import EMPTY_SLOT, JsonObject, Slot


@dataclass(frozen=True, slots=True)
class SequenceLengthPair:
    """Query and context extents for one attention sequence."""
    query: int
    context: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"query": encode(self.query), "context": encode(self.context)}


@dataclass(frozen=True, slots=True)
class CacheRepresentation:
    """Physical cache encoding and per-row payload geometry."""
    region: str
    dtype: DTypeCode
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    suffix_dtype: Slot[DTypeCode] = EMPTY_SLOT
    group_size: Slot[int] = EMPTY_SLOT
    suffix_elements: Slot[int] = EMPTY_SLOT
    packed_elements: Slot[int] = EMPTY_SLOT
    row_bytes: Slot[int] = EMPTY_SLOT
    native_layer: Slot[int] = EMPTY_SLOT
    layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    producer: Slot[NodeId] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "region": encode(self.region), "dtype": encode(self.dtype),
            "scale_dtype": encode(self.scale_dtype), "suffix_dtype": encode(self.suffix_dtype),
            "group_size": encode(self.group_size), "suffix_elements": encode(self.suffix_elements),
            "packed_elements": encode(self.packed_elements), "row_bytes": encode(self.row_bytes),
            "native_layer": encode(self.native_layer), "layout": encode(self.layout), "producer": encode(self.producer),
        }


@dataclass(frozen=True, slots=True)
class AttentionTrafficPlan:
    """Query, cache, and score work issued by an attention launch."""
    sequences: tuple[SequenceLengthPair, ...] = ()
    logical_pairs: Slot[int] = EMPTY_SLOT
    local_pairs: Slot[int] = EMPTY_SLOT
    issued_pairs: Slot[int] = EMPTY_SLOT
    physical_query_rows: Slot[int] = EMPTY_SLOT
    physical_heads: Slot[int] = EMPTY_SLOT
    kv_splits: Slot[int] = EMPTY_SLOT
    query_bytes: Slot[float] = EMPTY_SLOT
    cache_read_bytes: Slot[float] = EMPTY_SLOT
    output_bytes: Slot[float] = EMPTY_SLOT
    score_flops: Slot[float] = EMPTY_SLOT
    cpa_sharded: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "sequences": encode(self.sequences), "logical_pairs": encode(self.logical_pairs),
            "local_pairs": encode(self.local_pairs), "issued_pairs": encode(self.issued_pairs),
            "physical_query_rows": encode(self.physical_query_rows),
            "physical_heads": encode(self.physical_heads), "kv_splits": encode(self.kv_splits),
            "query_bytes": encode(self.query_bytes), "cache_read_bytes": encode(self.cache_read_bytes),
            "output_bytes": encode(self.output_bytes), "score_flops": encode(self.score_flops),
            "cpa_sharded": encode(self.cpa_sharded),
        }


@dataclass(frozen=True, slots=True)
class CachePageGeometry:
    """Context partition and indexed-cache page geometry."""
    block_size: Slot[int] = EMPTY_SLOT
    manager_block_size: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    max_pages_per_request: Slot[int] = EMPTY_SLOT
    columns: Slot[int] = EMPTY_SLOT
    index_width: Slot[int] = EMPTY_SLOT
    kv_width: Slot[int] = EMPTY_SLOT
    context_partitions: Slot[int] = EMPTY_SLOT
    index_dtype: Slot[DTypeCode] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "block_size": encode(self.block_size), "manager_block_size": encode(self.manager_block_size),
            "page_size": encode(self.page_size),
            "max_pages_per_request": encode(self.max_pages_per_request), "columns": encode(self.columns),
            "index_width": encode(self.index_width), "kv_width": encode(self.kv_width),
            "context_partitions": encode(self.context_partitions), "index_dtype": encode(self.index_dtype),
        }


@dataclass(frozen=True, slots=True)
class AttentionTensorView:
    """Named native input and output tensor views of attention."""
    kind: Slot[op_enums.AttentionViewKind] = EMPTY_SLOT
    query_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    kv_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    query: Slot[TensorGeometry] = EMPTY_SLOT
    key: Slot[TensorGeometry] = EMPTY_SLOT
    value: Slot[TensorGeometry] = EMPTY_SLOT
    output: Slot[TensorGeometry] = EMPTY_SLOT
    block_table: Slot[TensorGeometry] = EMPTY_SLOT
    sequence_lengths: Slot[TensorGeometry] = EMPTY_SLOT
    mask: Slot[TensorGeometry] = EMPTY_SLOT
    operands: tuple[TensorGeometry, ...] = ()
    outputs: tuple[TensorGeometry, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind), "query_layout": encode(self.query_layout),
            "kv_layout": encode(self.kv_layout), "query": encode(self.query), "key": encode(self.key),
            "value": encode(self.value), "output": encode(self.output),
            "block_table": encode(self.block_table), "sequence_lengths": encode(self.sequence_lengths),
            "mask": encode(self.mask), "operands": encode(self.operands), "outputs": encode(self.outputs),
        }


CaptureMode = Literal["eager", "aclgraph_full", "aclgraph_piecewise"]
ControlEdgeKind = Literal["control_deps", "control_inputs", "barrier_after", "event_deps", "barrier_deps", "event_rewrite"]


@dataclass(frozen=True, slots=True)
class CaptureSplitSource:
    """Source call whose expansion produced this kernel."""
    family: OpFamilyId
    recipe: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"family": encode(self.family), "recipe": encode(self.recipe)}


@dataclass(frozen=True, slots=True)
class PhysicalCaptureDeclaration:
    """Frozen capture and host synchronization facts for one occurrence."""
    layer: Slot[int] = EMPTY_SLOT
    segment: Slot[CaptureSegmentKey] = EMPTY_SLOT
    segment_ordinal: int | str = 0
    epoch: int = 0
    bucket: Slot[int] = EMPTY_SLOT
    mode: Slot[CaptureMode] = EMPTY_SLOT
    requires_mutable_task_update: Slot[bool] = EMPTY_SLOT
    requires_d2h_sync: Slot[bool] = EMPTY_SLOT
    host_sync: Slot[bool] = EMPTY_SLOT
    producer_scope: op_enums.CaptureProducerScope = ""
    capture_generation: Slot[int] = EMPTY_SLOT
    baked_stream_id: Slot[int] = EMPTY_SLOT
    baked_task_ordinal_range: Slot[IntSpan] = EMPTY_SLOT
    graph_captured: Slot[bool] = EMPTY_SLOT
    capture_split_source: Slot[CaptureSplitSource] = EMPTY_SLOT
    draft_step: Slot[int] = EMPTY_SLOT
    spec_module_idx: Slot[int] = EMPTY_SLOT
    captured_execution_mode: Slot[op_enums.CapturedExecutionMode] = EMPTY_SLOT
    graph_replay_scope: Slot[op_enums.GraphReplayScope] = EMPTY_SLOT
    graph_physical_query_rows: Slot[int] = EMPTY_SLOT
    capture_blocker: Slot[str] = EMPTY_SLOT
    capture_ineligible: Slot[bool] = EMPTY_SLOT
    graph_active_query_rows: Slot[int] = EMPTY_SLOT

    @property
    def capture_mode(self) -> Slot[CaptureMode]:
        return self.mode

    @property
    def dispatch_flags(self) -> tuple[Slot[bool], Slot[bool], Slot[bool]]:
        return self.requires_d2h_sync, self.host_sync, self.requires_mutable_task_update

    @property
    def synchronizes_host(self) -> bool:
        return self.requires_d2h_sync.value_or(False) or self.host_sync.value_or(False)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layer": encode(self.layer), "segment": encode(self.segment),
            "segment_ordinal": encode(self.segment_ordinal), "epoch": encode(self.epoch),
            "bucket": encode(self.bucket), "mode": encode(self.mode),
            "requires_mutable_task_update": encode(self.requires_mutable_task_update),
            "requires_d2h_sync": encode(self.requires_d2h_sync), "host_sync": encode(self.host_sync),
            "producer_scope": encode(self.producer_scope),
            "capture_generation": encode(self.capture_generation),
            "baked_stream_id": encode(self.baked_stream_id),
            "baked_task_ordinal_range": encode(self.baked_task_ordinal_range),
            "graph_captured": encode(self.graph_captured),
            "capture_split_source": encode(self.capture_split_source),
            "draft_step": encode(self.draft_step), "spec_module_idx": encode(self.spec_module_idx),
            "captured_execution_mode": encode(self.captured_execution_mode),
            "graph_replay_scope": encode(self.graph_replay_scope),
            "graph_physical_query_rows": encode(self.graph_physical_query_rows),
            "graph_active_query_rows": encode(self.graph_active_query_rows),
            "capture_blocker": encode(self.capture_blocker), "capture_ineligible": encode(self.capture_ineligible),
        }


@dataclass(frozen=True, slots=True)
class PortBindingRecord:
    """One positional operand and its upstream output port."""
    producer: NodeId
    port: PortName

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"producer": encode(self.producer), "port": encode(self.port)}

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.producer), wire(self.port))


@dataclass(frozen=True, slots=True)
class RetainedPortRecord:
    """One retained tensor output of a contracted operator."""
    value_id: PortName
    port_id: PortName
    dtype: DTypeCode
    layout: op_enums.TensorLayout
    shape: tuple[int, ...]
    storage_bytes: Slot[int] = EMPTY_SLOT
    public: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "value_id": encode(self.value_id), "port_id": encode(self.port_id), "dtype": encode(self.dtype),
            "layout": encode(self.layout), "shape": encode(self.shape),
            "storage_bytes": encode(self.storage_bytes), "public": encode(self.public),
        }


@dataclass(frozen=True, slots=True)
class ControlEdgeRecord:
    """A control predecessor and the declaration that introduced it."""
    predecessor: NodeId
    kind: ControlEdgeKind = "control_deps"
    rewritten_from: Slot[NodeId] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "predecessor": encode(self.predecessor), "kind": encode(self.kind),
            "rewritten_from": encode(self.rewritten_from),
        }


@dataclass(frozen=True, slots=True)
class KvPortGeometry:
    """Physical cache plane footprint for one KV port."""
    port: PortName
    heads: int
    width: int
    dtype: DTypeCode
    row_bytes: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port": encode(self.port), "heads": encode(self.heads), "width": encode(self.width),
            "dtype": encode(self.dtype), "row_bytes": encode(self.row_bytes),
        }


@dataclass(frozen=True, slots=True)
class RequestShapeRecord:
    """Per-request operator shape."""
    request_id: str
    shape: tuple[int, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"request_id": encode(self.request_id), "shape": encode(self.shape)}


@dataclass(frozen=True, slots=True)
class PackedProjectionSlice:
    """Projection region within packed tensor storage."""
    port: PortName
    rows: IntSpan
    columns: IntSpan

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"port": encode(self.port), "rows": encode(self.rows), "columns": encode(self.columns)}


@dataclass(frozen=True, slots=True)
class OpPortContract:
    """Positional operands, controls, output declarations, and tensor views."""
    input_bindings: Slot[tuple[PortBindingRecord, ...]] = EMPTY_SLOT
    retained_ports: Slot[tuple[RetainedPortRecord, ...]] = EMPTY_SLOT
    control_edges: Slot[tuple[ControlEdgeRecord, ...]] = EMPTY_SLOT
    alias_of: Slot[NodeId] = EMPTY_SLOT
    activation_producer: Slot[NodeId] = EMPTY_SLOT
    payload_producer: Slot[NodeId] = EMPTY_SLOT
    topk_ids_producer: Slot[NodeId] = EMPTY_SLOT
    primary_output: Slot[PortName] = EMPTY_SLOT
    source_input: Slot[PortName] = EMPTY_SLOT
    source_output: Slot[PortName] = EMPTY_SLOT
    published_call_output: Slot[PortName] = EMPTY_SLOT
    input_rows: Slot[int] = EMPTY_SLOT
    input_tensor_count: Slot[int] = EMPTY_SLOT
    output_count: Slot[int] = EMPTY_SLOT
    materialized: Slot[bool] = EMPTY_SLOT
    component_exit: Slot[bool] = EMPTY_SLOT
    materialization: Slot[op_enums.Materialization] = EMPTY_SLOT
    materialization_reason: Slot[op_enums.MaterializationReason] = EMPTY_SLOT
    layout_b: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    layout_key: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    layout_query: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    source_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT
    target_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT
    output_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT
    native_tensor_view: Slot[TensorGeometry] = EMPTY_SLOT
    native_tensor_views: tuple[TensorGeometry, ...] = ()
    tensor_inputs: tuple[TensorGeometry, ...] = ()
    tensor_outputs: tuple[TensorGeometry, ...] = ()
    source_views: tuple[TensorGeometry, ...] = ()
    compact_indices_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    input_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    output_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    vision_slice_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    vision_slice_start: Slot[tuple[int, ...]] = EMPTY_SLOT
    outputs: tuple[PortName, ...] = ()
    kv_ports: tuple[KvPortGeometry, ...] = ()
    request_shapes: tuple[RequestShapeRecord, ...] = ()
    packed_projection_slices: tuple[PackedProjectionSlice, ...] = ()
    input_port_versions: tuple[TensorGeometry, ...] = ()
    output_port_aliases: tuple[TensorGeometry, ...] = ()
    producer_link: Slot[PortBindingRecord] = EMPTY_SLOT
    affine_realizations: tuple[AffinePortRealization, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "input_port_versions": encode(self.input_port_versions),
            "output_port_aliases": encode(self.output_port_aliases),
            "producer_link": encode(self.producer_link), "input_bindings": encode(self.input_bindings),
            "retained_ports": encode(self.retained_ports), "control_edges": encode(self.control_edges),
            "alias_of": encode(self.alias_of), "activation_producer": encode(self.activation_producer),
            "payload_producer": encode(self.payload_producer),
            "topk_ids_producer": encode(self.topk_ids_producer),
            "primary_output": encode(self.primary_output), "source_input": encode(self.source_input),
            "source_output": encode(self.source_output),
            "published_call_output": encode(self.published_call_output),
            "input_rows": encode(self.input_rows), "input_tensor_count": encode(self.input_tensor_count),
            "output_count": encode(self.output_count), "materialized": encode(self.materialized),
            "component_exit": encode(self.component_exit), "materialization": encode(self.materialization),
            "materialization_reason": encode(self.materialization_reason),
            "layout_b": encode(self.layout_b), "layout_key": encode(self.layout_key),
            "layout_query": encode(self.layout_query), "source_layout": encode(self.source_layout),
            "target_layout": encode(self.target_layout), "output_layout": encode(self.output_layout),
            "native_tensor_view": encode(self.native_tensor_view),
            "native_tensor_views": encode(self.native_tensor_views),
            "tensor_inputs": encode(self.tensor_inputs), "tensor_outputs": encode(self.tensor_outputs),
            "source_views": encode(self.source_views),
            "compact_indices_shape": encode(self.compact_indices_shape),
            "input_shape": encode(self.input_shape), "output_shape": encode(self.output_shape),
            "vision_slice_shape": encode(self.vision_slice_shape),
            "vision_slice_start": encode(self.vision_slice_start), "outputs": encode(self.outputs),
            "kv_ports": encode(self.kv_ports), "request_shapes": encode(self.request_shapes),
            "packed_projection_slices": encode(self.packed_projection_slices),
            "affine_realizations": encode(self.affine_realizations),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.input_port_versions), wire(self.output_port_aliases), wire(self.producer_link), wire(self.input_bindings),
            wire(self.retained_ports), wire(self.control_edges), wire(self.alias_of), wire(self.activation_producer),
            wire(self.payload_producer), wire(self.topk_ids_producer), wire(self.primary_output), wire(self.source_input),
            wire(self.source_output), wire(self.published_call_output), wire(self.input_rows), wire(self.input_tensor_count),
            wire(self.output_count), wire(self.materialized), wire(self.component_exit), wire(self.materialization),
            wire(self.materialization_reason), wire(self.layout_b), wire(self.layout_key), wire(self.layout_query),
            wire(self.source_layout), wire(self.target_layout), wire(self.output_layout), wire(self.native_tensor_view),
            wire(self.native_tensor_views), wire(self.tensor_inputs), wire(self.tensor_outputs), wire(self.source_views),
            wire(self.compact_indices_shape), wire(self.input_shape), wire(self.output_shape), wire(self.vision_slice_shape),
            wire(self.vision_slice_start), wire(self.outputs), wire(self.kv_ports), wire(self.request_shapes),
            wire(self.packed_projection_slices), wire(self.affine_realizations),
        )

EMPTY_OP_PORT_CONTRACT = OpPortContract()


@dataclass(frozen=True, slots=True)
class WeightQuantContract:
    """Exact checkpoint weight packing and quantization declarations."""
    dynamic_act: Slot[bool] = EMPTY_SLOT
    msd_scale_bias: Slot[bool] = EMPTY_SLOT
    pack_format: Slot[op_enums.WeightPackFormat] = EMPTY_SLOT
    quant_format_id: Slot[ResourceKey] = EMPTY_SLOT
    quant_mode: Slot[op_enums.QuantMode] = EMPTY_SLOT
    packed_fp4_per_byte: Slot[int] = EMPTY_SLOT
    packed_int4_per_byte: Slot[int] = EMPTY_SLOT
    second_level_scale_bits: Slot[int] = EMPTY_SLOT
    transform_bytes: Slot[int] = EMPTY_SLOT
    weight_only_bits: Slot[int] = EMPTY_SLOT
    storage_scale_format: Slot[op_enums.ScaleFormat] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dynamic_act": encode(self.dynamic_act), "msd_scale_bias": encode(self.msd_scale_bias),
            "pack_format": encode(self.pack_format), "quant_format_id": encode(self.quant_format_id),
            "quant_mode": encode(self.quant_mode), "packed_fp4_per_byte": encode(self.packed_fp4_per_byte),
            "packed_int4_per_byte": encode(self.packed_int4_per_byte),
            "second_level_scale_bits": encode(self.second_level_scale_bits),
            "transform_bytes": encode(self.transform_bytes),
            "weight_only_bits": encode(self.weight_only_bits), "storage_scale_format": encode(self.storage_scale_format),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.dynamic_act), wire(self.msd_scale_bias), wire(self.pack_format), wire(self.quant_format_id),
            wire(self.quant_mode), wire(self.packed_fp4_per_byte), wire(self.packed_int4_per_byte),
            wire(self.second_level_scale_bits), wire(self.transform_bytes), wire(self.weight_only_bits),
            wire(self.storage_scale_format),
        )

EMPTY_WEIGHT_QUANT_CONTRACT = WeightQuantContract()

LinearMethodCode = Literal[
    "dense", "w8a8", "w4a8", "w4a16", "w8a16", "w4a4_laos", "fp8", "mx_fp8", "mx_fp4", "none",
]
ActivationQuantKind = Literal["none", "static_per_tensor", "dynamic_per_token", "dynamic_mx32", "pd_mixed"]


@dataclass(frozen=True, slots=True)
class OpQuantContract:
    """Operand precision, scale geometry, and quantized matrix work."""
    accum_dtype: Slot[DTypeCode] = EMPTY_SLOT
    beta_dtype: Slot[DTypeCode] = EMPTY_SLOT
    combine_dtype: Slot[DTypeCode] = EMPTY_SLOT
    comm_dtype: Slot[DTypeCode] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dispatch_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dt_bias_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dtype_a: Slot[DTypeCode] = EMPTY_SLOT
    dtype_b: Slot[DTypeCode] = EMPTY_SLOT
    histogram_dtype: Slot[DTypeCode] = EMPTY_SLOT
    index_dtype: Slot[DTypeCode] = EMPTY_SLOT
    input_dtype: Slot[DTypeCode] = EMPTY_SLOT
    kv_cache_dtype: Slot[DTypeCode] = EMPTY_SLOT
    norm_parameter_dtype: Slot[DTypeCode] = EMPTY_SLOT
    norm_weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    payload_dtype: Slot[DTypeCode] = EMPTY_SLOT
    query_dtype: Slot[DTypeCode] = EMPTY_SLOT
    router_weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    selection_output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    slot_dtype: Slot[DTypeCode] = EMPTY_SLOT
    source_dtype: Slot[DTypeCode] = EMPTY_SLOT
    state_dtype: Slot[DTypeCode] = EMPTY_SLOT
    topk_ids_dtype: Slot[DTypeCode] = EMPTY_SLOT
    weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    activation_scale_format: Slot[op_enums.ScaleFormat] = EMPTY_SLOT
    compute_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    compute_format_origin: Slot[op_enums.ComputeFormatOrigin] = EMPTY_SLOT
    declared_compute_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    execution_compute_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    input_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    output_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    weight_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    scale_format: Slot[op_enums.ScaleFormat] = EMPTY_SLOT
    weight_scale_format: Slot[op_enums.ScaleFormat] = EMPTY_SLOT
    packed_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    weight_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    precision_resolution_reason: Slot[op_enums.PrecisionResolutionReason] = EMPTY_SLOT
    precision_abi_signature: Slot[str] = EMPTY_SLOT
    quantization_scope: Slot[op_enums.QuantScope] = EMPTY_SLOT
    scale_granularity: Slot[op_enums.ScaleGranularity] = EMPTY_SLOT
    kv_cache_tag: Slot[op_enums.KvCacheTag] = EMPTY_SLOT
    dequant: Slot[op_enums.Dequantization] = EMPTY_SLOT
    comm_quant_mode: Slot[op_enums.CommQuantMode] = EMPTY_SLOT
    dispatch_quant_mode: Slot[op_enums.CommQuantMode] = EMPTY_SLOT
    linear_method: Slot[LinearMethodCode] = EMPTY_SLOT
    activation_quant_mode: Slot[ActivationQuantKind] = EMPTY_SLOT
    int8_weight_metadata: Slot[Literal["scale_only", "scale_offset"]] = EMPTY_SLOT
    weight_storage_format: Slot[QuantFormatSpec] = EMPTY_SLOT
    matrix_epilogue: Slot[MatrixEpilogueContract] = EMPTY_SLOT
    kv_channel_quantization: Slot[KvChannelQuantization] = EMPTY_SLOT
    activation_group_size: Slot[int] = EMPTY_SLOT
    mx_scale_bytes: Slot[int] = EMPTY_SLOT
    packed_elements: Slot[int] = EMPTY_SLOT
    scale_count: Slot[int] = EMPTY_SLOT
    scale_group: Slot[int] = EMPTY_SLOT
    group_size: Slot[int] = EMPTY_SLOT
    packed_weight_bytes: Slot[int] = EMPTY_SLOT
    weight_payload_bytes: Slot[float] = EMPTY_SLOT
    activation_scale_bytes: Slot[float] = EMPTY_SLOT
    dequant_ops_per_weight: Slot[float] = EMPTY_SLOT
    dequant_weight_elements: Slot[float] = EMPTY_SLOT
    fixpipe_bytes: Slot[float] = EMPTY_SLOT
    weight_offset: Slot[float] = EMPTY_SLOT
    weight_scale_bytes: Slot[float] = EMPTY_SLOT
    activation_scale_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    native_scale_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    scale_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    weight_block: Slot[tuple[int, ...]] = EMPTY_SLOT
    weight_scale_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    layer_quant_overrides: tuple[LayerQuantBinding, ...] = ()
    activation_format: Slot[DTypeCode] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "activation_format": encode(self.activation_format), "accum_dtype": encode(self.accum_dtype),
            "beta_dtype": encode(self.beta_dtype), "combine_dtype": encode(self.combine_dtype),
            "comm_dtype": encode(self.comm_dtype), "compute_dtype": encode(self.compute_dtype),
            "dispatch_dtype": encode(self.dispatch_dtype), "dt_bias_dtype": encode(self.dt_bias_dtype),
            "dtype_a": encode(self.dtype_a), "dtype_b": encode(self.dtype_b),
            "histogram_dtype": encode(self.histogram_dtype), "index_dtype": encode(self.index_dtype),
            "input_dtype": encode(self.input_dtype), "kv_cache_dtype": encode(self.kv_cache_dtype),
            "norm_parameter_dtype": encode(self.norm_parameter_dtype),
            "norm_weight_dtype": encode(self.norm_weight_dtype), "output_dtype": encode(self.output_dtype),
            "payload_dtype": encode(self.payload_dtype), "query_dtype": encode(self.query_dtype),
            "router_weight_dtype": encode(self.router_weight_dtype),
            "scale_dtype": encode(self.scale_dtype),
            "selection_output_dtype": encode(self.selection_output_dtype),
            "slot_dtype": encode(self.slot_dtype), "source_dtype": encode(self.source_dtype),
            "state_dtype": encode(self.state_dtype), "topk_ids_dtype": encode(self.topk_ids_dtype),
            "weight_dtype": encode(self.weight_dtype),
            "activation_scale_format": encode(self.activation_scale_format),
            "compute_format": encode(self.compute_format),
            "compute_format_origin": encode(self.compute_format_origin),
            "declared_compute_format": encode(self.declared_compute_format),
            "execution_compute_format": encode(self.execution_compute_format),
            "input_format": encode(self.input_format), "output_format": encode(self.output_format),
            "weight_format": encode(self.weight_format), "scale_format": encode(self.scale_format),
            "weight_scale_format": encode(self.weight_scale_format),
            "packed_layout": encode(self.packed_layout), "weight_layout": encode(self.weight_layout),
            "precision_resolution_reason": encode(self.precision_resolution_reason),
            "precision_abi_signature": encode(self.precision_abi_signature),
            "quantization_scope": encode(self.quantization_scope),
            "scale_granularity": encode(self.scale_granularity), "kv_cache_tag": encode(self.kv_cache_tag),
            "dequant": encode(self.dequant), "comm_quant_mode": encode(self.comm_quant_mode),
            "dispatch_quant_mode": encode(self.dispatch_quant_mode),
            "linear_method": encode(self.linear_method),
            "activation_quant_mode": encode(self.activation_quant_mode),
            "int8_weight_metadata": encode(self.int8_weight_metadata),
            "weight_storage_format": encode(self.weight_storage_format),
            "matrix_epilogue": encode(self.matrix_epilogue),
            "kv_channel_quantization": encode(self.kv_channel_quantization),
            "activation_group_size": encode(self.activation_group_size),
            "mx_scale_bytes": encode(self.mx_scale_bytes), "packed_elements": encode(self.packed_elements),
            "scale_count": encode(self.scale_count), "scale_group": encode(self.scale_group),
            "group_size": encode(self.group_size), "packed_weight_bytes": encode(self.packed_weight_bytes), "weight_payload_bytes": encode(self.weight_payload_bytes),
            "activation_scale_bytes": encode(self.activation_scale_bytes),
            "dequant_ops_per_weight": encode(self.dequant_ops_per_weight),
            "dequant_weight_elements": encode(self.dequant_weight_elements),
            "fixpipe_bytes": encode(self.fixpipe_bytes), "weight_offset": encode(self.weight_offset),
            "weight_scale_bytes": encode(self.weight_scale_bytes),
            "activation_scale_shape": encode(self.activation_scale_shape),
            "native_scale_shape": encode(self.native_scale_shape), "scale_shape": encode(self.scale_shape),
            "weight_block": encode(self.weight_block),
            "weight_scale_shape": encode(self.weight_scale_shape),
            "layer_quant_overrides": encode(self.layer_quant_overrides),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.activation_format), wire(self.accum_dtype), wire(self.beta_dtype), wire(self.combine_dtype), wire(self.comm_dtype),
            wire(self.compute_dtype), wire(self.dispatch_dtype), wire(self.dt_bias_dtype), wire(self.dtype_a), wire(self.dtype_b),
            wire(self.histogram_dtype), wire(self.index_dtype), wire(self.input_dtype), wire(self.kv_cache_dtype),
            wire(self.norm_parameter_dtype), wire(self.norm_weight_dtype), wire(self.output_dtype), wire(self.payload_dtype),
            wire(self.query_dtype), wire(self.router_weight_dtype), wire(self.scale_dtype), wire(self.selection_output_dtype),
            wire(self.slot_dtype), wire(self.source_dtype), wire(self.state_dtype), wire(self.topk_ids_dtype), wire(self.weight_dtype),
            wire(self.activation_scale_format), wire(self.compute_format), wire(self.compute_format_origin),
            wire(self.declared_compute_format), wire(self.execution_compute_format), wire(self.input_format), wire(self.output_format),
            wire(self.weight_format), wire(self.scale_format), wire(self.weight_scale_format), wire(self.packed_layout),
            wire(self.weight_layout), wire(self.precision_resolution_reason), wire(self.precision_abi_signature),
            wire(self.quantization_scope), wire(self.scale_granularity), wire(self.kv_cache_tag), wire(self.dequant),
            wire(self.comm_quant_mode), wire(self.dispatch_quant_mode), wire(self.linear_method), wire(self.activation_quant_mode),
            wire(self.int8_weight_metadata), wire(self.weight_storage_format), wire(self.matrix_epilogue),
            wire(self.kv_channel_quantization), wire(self.activation_group_size), wire(self.mx_scale_bytes), wire(self.packed_elements),
            wire(self.scale_count), wire(self.scale_group), wire(self.group_size), wire(self.packed_weight_bytes),
            wire(self.weight_payload_bytes), wire(self.activation_scale_bytes), wire(self.dequant_ops_per_weight),
            wire(self.dequant_weight_elements), wire(self.fixpipe_bytes), wire(self.weight_offset), wire(self.weight_scale_bytes),
            wire(self.activation_scale_shape), wire(self.native_scale_shape), wire(self.scale_shape), wire(self.weight_block),
            wire(self.weight_scale_shape), wire(self.layer_quant_overrides),
        )

EMPTY_OP_QUANT_CONTRACT = OpQuantContract()


@dataclass(frozen=True, slots=True)
class RankShardSize:
    """Local shard size of one rank."""
    rank: int
    elements: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"rank": encode(self.rank), "elements": encode(self.elements)}


@dataclass(frozen=True, slots=True)
class PeerTrafficRow:
    """Directed payload and scale traffic from one source rank."""
    source_rank: int
    payload_bytes: tuple[float, ...] = ()
    scale_bytes: tuple[float, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "source_rank": encode(self.source_rank), "payload_bytes": encode(self.payload_bytes),
            "scale_bytes": encode(self.scale_bytes),
        }


@dataclass(frozen=True, slots=True)
class PeerTraffic:
    """Declared traffic cells or dense directed byte rows in rank order."""
    cells: tuple[PeerTrafficCell, ...] = ()
    rows: tuple[PeerTrafficRow, ...] = ()
    model: Slot[Literal["matrix", "uniform_peers", "directed"]] = EMPTY_SLOT
    source_bytes: tuple[float, ...] = ()
    direction: Literal["forward", "transpose"] = "forward"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "source_bytes": encode(self.source_bytes), "direction": encode(self.direction),
            "cells": encode(self.cells), "rows": encode(self.rows), "model": encode(self.model),
        }


@dataclass(frozen=True, slots=True)
class FusedExpertTransportGeometry:
    """Fused expert routing's two directed exchanges and expert matrix geometry."""

    base: MoeTransportGeometry = MoeTransportGeometry()
    intermediate: int = 0
    shared_intermediate: int = 0
    routed_rows: float = 0
    dispatch_link_bytes: float = 0
    combine_link_bytes: float = 0
    dispatch_traffic: Slot[PeerTraffic] = EMPTY_SLOT
    combine_traffic: Slot[PeerTraffic] = EMPTY_SLOT
    gmm1_msd_w4a8: bool = False
    gmm2_msd_w4a8: bool = False
    abi_variant_extension: bool = False

    def projection_flops(self, width: int, *, ungated: bool, mode_one: bool) -> float:
        up = self.intermediate if ungated and mode_one else 2 * self.intermediate
        down = 2 * self.intermediate if ungated and not mode_one else self.intermediate
        routed = self.routed_rows * (up * (1 + self.gmm1_msd_w4a8) + down * (1 + self.gmm2_msd_w4a8))
        shared = self.base.logical_rows.value_or(0) * self.shared_intermediate * (4 if ungated else 3)
        return 2 * width * (routed + shared)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "base": encode(self.base),
            "intermediate": encode(self.intermediate), "shared_intermediate": encode(self.shared_intermediate),
            "routed_rows": encode(self.routed_rows), "dispatch_link_bytes": encode(self.dispatch_link_bytes),
            "combine_link_bytes": encode(self.combine_link_bytes), "dispatch_traffic": encode(self.dispatch_traffic),
            "combine_traffic": encode(self.combine_traffic), "gmm1_msd_w4a8": encode(self.gmm1_msd_w4a8),
            "gmm2_msd_w4a8": encode(self.gmm2_msd_w4a8), "abi_variant_extension": encode(self.abi_variant_extension),
        }


@dataclass(frozen=True, slots=True)
class SequenceParallelDeclaration:
    """Sequence split and collective placement at an operator boundary."""
    enabled: bool
    axis: Slot[AxisName] = EMPTY_SLOT
    degree: Slot[int] = EMPTY_SLOT
    gathered: Slot[bool] = EMPTY_SLOT
    reduce_scattered: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "enabled": encode(self.enabled), "axis": encode(self.axis), "degree": encode(self.degree),
            "gathered": encode(self.gathered), "reduce_scattered": encode(self.reduce_scattered),
        }


@dataclass(frozen=True, slots=True)
class OpShardingContract(OpShardingFields):
    """Rank placement, local shard geometry, and collective traffic declarations."""
    peer_traffic: Slot[PeerTraffic] = EMPTY_SLOT
    shipping_collective_policy: Slot[QuantizedCommPolicy] = EMPTY_SLOT
    sequence_parallel: Slot[SequenceParallelDeclaration] = EMPTY_SLOT
    assembled_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    group_ranks: tuple[int, ...] = ()
    group_rows: tuple[int, ...] = ()
    peer_shard_bytes: tuple[int, ...] = ()
    rank_owned_rows: Slot[int] = EMPTY_SLOT
    source_owners: tuple[int, ...] = ()
    shard_sizes: tuple[RankShardSize, ...] = ()
    reverse_of_collective_parts: tuple[CommunicatorId, ...] = ()
    local_tp_axis: Slot[AxisName] = EMPTY_SLOT
    local_tp_stage: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "local_tp_axis": encode(self.local_tp_axis), "local_tp_stage": encode(self.local_tp_stage),
            "pcp_c2_ring_write_rows": encode(self.pcp_c2_ring_write_rows),
            "pcp_c2_genuine_ring_writes": encode(self.pcp_c2_genuine_ring_writes),
            "pcp_c2_peer_send_counts": encode(self.pcp_c2_peer_send_counts),
            "local_tp_partition": encode(self.local_tp_partition),
            "local_tp_stride": encode(self.local_tp_stride),
            "local_tp_template_rows": encode(self.local_tp_template_rows),
            "comm_axis": encode(self.comm_axis), "group_axis": encode(self.group_axis),
            "kda_parallel_axis": encode(self.kda_parallel_axis), "collective": encode(self.collective),
            "collective_id": encode(self.collective_id),
            "reverse_of_collective": encode(self.reverse_of_collective),
            "reduce_op": encode(self.reduce_op), "gather_position": encode(self.gather_position),
            "ep_alltoall_relay_stage": encode(self.ep_alltoall_relay_stage),
            "tp_output_placement": encode(self.tp_output_placement),
            "traffic_model": encode(self.traffic_model), "cp": encode(self.cp),
            "cp_interleave": encode(self.cp_interleave),
            "cp_kv_cache_interleave_size": encode(self.cp_kv_cache_interleave_size),
            "data_parallel_context": encode(self.data_parallel_context),
            "dcp_degree": encode(self.dcp_degree), "dcp_row_shard": encode(self.dcp_row_shard),
            "destination_stage": encode(self.destination_stage), "dp": encode(self.dp),
            "ep": encode(self.ep), "ep_rank": encode(self.ep_rank), "group_count": encode(self.group_count),
            "comm_group_size": encode(self.comm_group_size), "local_heads": encode(self.local_heads),
            "local_experts": encode(self.local_experts), "local_tp_width": encode(self.local_tp_width),
            "pcp": encode(self.pcp), "pcp_peer_rows": encode(self.pcp_peer_rows),
            "pcp_c2_ring_rows": encode(self.pcp_c2_ring_rows),
            "pcp_c2_send_rows": encode(self.pcp_c2_send_rows), "row_shard_tp": encode(self.row_shard_tp),
            "source_stage": encode(self.source_stage), "steps": encode(self.steps), "tp": encode(self.tp),
            "local_tp_degree": encode(self.local_tp_degree),
            "ep_alltoall_physical_row_start": encode(self.ep_alltoall_physical_row_start),
            "ep_alltoall_physical_row_stop": encode(self.ep_alltoall_physical_row_stop),
            "ep_alltoall_segment_expert_bank_rows": encode(self.ep_alltoall_segment_expert_bank_rows),
            "assembled_bytes": encode(self.assembled_bytes),
            "ep_alltoall_weight_scale": encode(self.ep_alltoall_weight_scale),
            "ep_overlap_ratio": encode(self.ep_overlap_ratio),
            "padded_exchange_bytes": encode(self.padded_exchange_bytes),
            "wire_bytes": encode(self.wire_bytes), "dcp_q_replicate": encode(self.dcp_q_replicate),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "ep_alltoall_overlap_branch": encode(self.ep_alltoall_overlap_branch),
            "ep_transport_mode": encode(self.ep_transport_mode),
            "quantized_allreduce": encode(self.quantized_allreduce), "replicated": encode(self.replicated),
            "sp": encode(self.sp), "local_tp_applied": encode(self.local_tp_applied),
            "idle_pcp_hupdate": encode(self.idle_pcp_hupdate), "pcp_restore": encode(self.pcp_restore),
            "transpose_of_source_assignments": encode(self.transpose_of_source_assignments),
            "ep_alltoall_column_cut": encode(self.ep_alltoall_column_cut),
            "ep_alltoall_column_span": encode(self.ep_alltoall_column_span),
            "ep_alltoall_row_cut": encode(self.ep_alltoall_row_cut),
            "peer_traffic": encode(self.peer_traffic),
            "shipping_collective_policy": encode(self.shipping_collective_policy),
            "sequence_parallel": encode(self.sequence_parallel),
            "assembled_shape": encode(self.assembled_shape), "group_ranks": encode(self.group_ranks),
            "group_rows": encode(self.group_rows), "peer_shard_bytes": encode(self.peer_shard_bytes),
            "rank_owned_rows": encode(self.rank_owned_rows), "source_owners": encode(self.source_owners),
            "shard_sizes": encode(self.shard_sizes),
            "reverse_of_collective_parts": encode(self.reverse_of_collective_parts),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.local_tp_axis), wire(self.local_tp_stage), wire(self.pcp_c2_ring_write_rows),
            wire(self.pcp_c2_genuine_ring_writes), wire(self.pcp_c2_peer_send_counts), wire(self.local_tp_partition),
            wire(self.local_tp_stride), wire(self.local_tp_template_rows), wire(self.comm_axis),
            wire(self.group_axis), wire(self.kda_parallel_axis), wire(self.collective), wire(self.collective_id),
            wire(self.reverse_of_collective), wire(self.reduce_op), wire(self.gather_position),
            wire(self.ep_alltoall_relay_stage), wire(self.tp_output_placement), wire(self.traffic_model),
            wire(self.cp), wire(self.cp_interleave), wire(self.cp_kv_cache_interleave_size),
            wire(self.data_parallel_context), wire(self.dcp_degree), wire(self.dcp_row_shard),
            wire(self.destination_stage), wire(self.dp), wire(self.ep), wire(self.ep_rank), wire(self.group_count),
            wire(self.comm_group_size), wire(self.local_heads), wire(self.local_experts), wire(self.local_tp_width),
            wire(self.pcp), wire(self.pcp_peer_rows), wire(self.pcp_c2_ring_rows), wire(self.pcp_c2_send_rows),
            wire(self.row_shard_tp), wire(self.source_stage), wire(self.steps), wire(self.tp),
            wire(self.local_tp_degree), wire(self.ep_alltoall_physical_row_start),
            wire(self.ep_alltoall_physical_row_stop), wire(self.ep_alltoall_segment_expert_bank_rows),
            wire(self.assembled_bytes), wire(self.ep_alltoall_weight_scale), wire(self.ep_overlap_ratio),
            wire(self.padded_exchange_bytes), wire(self.wire_bytes), wire(self.dcp_q_replicate),
            wire(self.enable_pcp_o_proj_weight_sharding), wire(self.enable_shared_expert_dp),
            wire(self.ep_alltoall_overlap_branch), wire(self.ep_transport_mode), wire(self.quantized_allreduce),
            wire(self.replicated), wire(self.sp), wire(self.local_tp_applied), wire(self.idle_pcp_hupdate),
            wire(self.pcp_restore), wire(self.transpose_of_source_assignments), wire(self.ep_alltoall_column_cut),
            wire(self.ep_alltoall_column_span), wire(self.ep_alltoall_row_cut), wire(self.peer_traffic),
            wire(self.shipping_collective_policy), wire(self.sequence_parallel), wire(self.assembled_shape),
            wire(self.group_ranks), wire(self.group_rows), wire(self.peer_shard_bytes), wire(self.rank_owned_rows),
            wire(self.source_owners), wire(self.shard_sizes), wire(self.reverse_of_collective_parts),
        )

EMPTY_OP_SHARDING_CONTRACT = OpShardingContract()


@dataclass(frozen=True, slots=True)
class StructureOpSemantics:
    """Typed operator, audit, and attention structure facts."""
    norm_eps: Slot[float] = EMPTY_SLOT
    epsilon: Slot[float] = EMPTY_SLOT
    norm_weight_offset: Slot[float] = EMPTY_SLOT
    activation_beta: Slot[float] = EMPTY_SLOT
    activation_linear_beta: Slot[float] = EMPTY_SLOT
    scale: Slot[float] = EMPTY_SLOT
    norm_has_weight: Slot[bool] = EMPTY_SLOT
    norm_has_bias: Slot[bool] = EMPTY_SLOT
    causal: Slot[bool] = EMPTY_SLOT
    reduction_width: Slot[int] = EMPTY_SLOT
    activation_group_size: Slot[int] = EMPTY_SLOT
    window: Slot[int] = EMPTY_SLOT
    conv_kernel: Slot[int] = EMPTY_SLOT
    slots: Slot[int] = EMPTY_SLOT
    query_tokens: Slot[int] = EMPTY_SLOT
    context_tokens: Slot[int] = EMPTY_SLOT
    query_heads: Slot[int] = EMPTY_SLOT
    kv_heads: Slot[int] = EMPTY_SLOT
    head_dim: Slot[int] = EMPTY_SLOT
    cp: Slot[int] = EMPTY_SLOT
    norm_gamma_runtime_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    norm_gamma_storage_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    activation_kind: Slot[op_enums.ActivationKind] = EMPTY_SLOT
    state_layout: Slot[op_enums.RecurrentStateLayout] = EMPTY_SLOT
    commit_policy: Slot[op_enums.CommitPolicy] = EMPTY_SLOT
    activation_compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    state_dtype: Slot[DTypeCode] = EMPTY_SLOT
    conv_state_dtype: Slot[DTypeCode] = EMPTY_SLOT
    query_dtype: Slot[DTypeCode] = EMPTY_SLOT
    kv_dtype: Slot[DTypeCode] = EMPTY_SLOT
    execution: Slot[StructureExecutionDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "execution": encode(self.execution),
            "norm_eps": encode(self.norm_eps), "epsilon": encode(self.epsilon),
            "norm_weight_offset": encode(self.norm_weight_offset),
            "activation_beta": encode(self.activation_beta),
            "activation_linear_beta": encode(self.activation_linear_beta), "scale": encode(self.scale),
            "norm_has_weight": encode(self.norm_has_weight), "norm_has_bias": encode(self.norm_has_bias),
            "causal": encode(self.causal), "reduction_width": encode(self.reduction_width),
            "activation_group_size": encode(self.activation_group_size), "window": encode(self.window),
            "conv_kernel": encode(self.conv_kernel), "slots": encode(self.slots),
            "query_tokens": encode(self.query_tokens), "context_tokens": encode(self.context_tokens),
            "query_heads": encode(self.query_heads), "kv_heads": encode(self.kv_heads),
            "head_dim": encode(self.head_dim), "cp": encode(self.cp),
            "norm_gamma_runtime_format": encode(self.norm_gamma_runtime_format),
            "norm_gamma_storage_format": encode(self.norm_gamma_storage_format),
            "activation_kind": encode(self.activation_kind), "state_layout": encode(self.state_layout),
            "commit_policy": encode(self.commit_policy),
            "activation_compute_dtype": encode(self.activation_compute_dtype),
            "state_dtype": encode(self.state_dtype), "conv_state_dtype": encode(self.conv_state_dtype),
            "query_dtype": encode(self.query_dtype), "kv_dtype": encode(self.kv_dtype),
        }

EMPTY_STRUCTURE_OP_SEMANTICS = StructureOpSemantics()
_cache_canonical_defaults(
    EMPTY_OP_PORT_CONTRACT, EMPTY_WEIGHT_QUANT_CONTRACT, EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT, EMPTY_STRUCTURE_OP_SEMANTICS,
)
