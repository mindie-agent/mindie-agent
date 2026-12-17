# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed logical, fragment, and operator declaration records shared across L0"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from . import op_enums
from .bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    _cache_canonical_defaults,
)
from .cache_abi import KvPointwiseKind
from .domain_types import AxisName, NodeId, OpFamilyId, PortName, SymbolName
from .leaf_linkage import SpeculativeRole
from .op_extended_contracts import (
    FragmentExecutionDeclaration,
    FragmentSemanticFields,
    LogicalAbiDeclaration,
)
from .total_values import EMPTY_SLOT, JsonObject, Slot


@dataclass(frozen=True, slots=True)
class MemoryAccessDeclaration:
    """Byte traffic from one buffer or locality."""
    buffer: str
    direction: Literal["read", "write", "readwrite"]
    bytes: float
    residency: Slot[op_enums.MemoryResidency] = EMPTY_SLOT
    pipe: Slot[op_enums.MemoryPipe] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "buffer": encode(self.buffer), "direction": encode(self.direction), "bytes": encode(self.bytes),
            "residency": encode(self.residency), "pipe": encode(self.pipe),
        }

@dataclass(frozen=True, slots=True)
class MemfabricCallDeclaration:
    """A sparse memory-fabric transfer with explicit entry geometry."""
    kind: Slot[op_enums.MemoryFabricKind] = EMPTY_SLOT
    direction: Slot[Literal["read", "write", "d2h", "h2d"]] = EMPTY_SLOT
    source_scope: Slot[op_enums.MemoryScope] = EMPTY_SLOT
    destination_scope: Slot[op_enums.MemoryScope] = EMPTY_SLOT
    entries: Slot[int] = EMPTY_SLOT
    chunks: Slot[int] = EMPTY_SLOT
    rows: Slot[int] = EMPTY_SLOT
    row_bytes: Slot[int] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT
    rank: Slot[int] = EMPTY_SLOT
    source_rank: Slot[int] = EMPTY_SLOT
    destination_rank: Slot[int] = EMPTY_SLOT
    payload_bytes: Slot[float] = EMPTY_SLOT
    asynchronous: Slot[bool] = EMPTY_SLOT

    pages: Slot[int] = EMPTY_SLOT
    channel_bw_gbps: Slot[float] = EMPTY_SLOT
    channel_alpha_us: Slot[float] = EMPTY_SLOT
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind), "direction": encode(self.direction),
            "source_scope": encode(self.source_scope), "destination_scope": encode(self.destination_scope),
            "entries": encode(self.entries), "chunks": encode(self.chunks), "rows": encode(self.rows),
            "row_bytes": encode(self.row_bytes), "page_size": encode(self.page_size),
            "rank": encode(self.rank), "source_rank": encode(self.source_rank),
            "destination_rank": encode(self.destination_rank), "payload_bytes": encode(self.payload_bytes),
            "asynchronous": encode(self.asynchronous),
            "pages": encode(self.pages),
            "channel_bw_gbps": encode(self.channel_bw_gbps),
            "channel_alpha_us": encode(self.channel_alpha_us),
        }

@dataclass(frozen=True, slots=True)
class IntSpan:
    """Half-open span in an explicitly declared coordinate space."""
    start: int
    stop: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"start": encode(self.start), "stop": encode(self.stop)}

@dataclass(frozen=True, slots=True)
class TensorLayoutDeclaration:
    """Strided tensor layout and its storage extent."""
    shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    strides: tuple[int, ...] = ()
    storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    format: op_enums.TensorLayout | Literal[""] = ""
    offset: int = 0
    storage_elements: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "shape": encode(self.shape), "strides": encode(self.strides),
            "storage_shape": encode(self.storage_shape), "format": encode(self.format),
            "offset": encode(self.offset), "storage_elements": encode(self.storage_elements),
        }

@dataclass(frozen=True, slots=True)
class TensorGeometry:
    """One named tensor and its logical or physical view."""
    port: PortName
    dtype: Slot[DTypeCode] = EMPTY_SLOT
    shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT
    storage_bytes: Slot[int] = EMPTY_SLOT
    producer: Slot[NodeId] = EMPTY_SLOT
    producer_port: Slot[PortName] = EMPTY_SLOT
    data_version: Slot[int | str] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"data_version": encode(self.data_version), "port": encode(self.port), "dtype": encode(self.dtype),
                "shape": encode(self.shape), "layout": encode(self.layout), "storage_bytes": encode(self.storage_bytes),
                "producer": encode(self.producer), "producer_port": encode(self.producer_port)}

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (wire(self.data_version), wire(self.port), wire(self.dtype), wire(self.shape),
                wire(self.layout), wire(self.storage_bytes), wire(self.producer), wire(self.producer_port))

@dataclass(frozen=True, slots=True)
class DeclarationSource:
    """Qualified source location of a declaration."""
    name: str
    repository: str = ""
    revision: str = ""
    path: str = ""
    symbol: str = ""
    url: str = ""
    line: Slot[int] = EMPTY_SLOT
    sha256: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "sha256": encode(self.sha256), "name": encode(self.name), "repository": encode(self.repository),
            "revision": encode(self.revision), "path": encode(self.path), "symbol": encode(self.symbol),
            "url": encode(self.url), "line": encode(self.line),
        }

@dataclass(frozen=True, slots=True)
class NativeSelection:
    """Selection result and its named implementation witness."""
    implementation: str = ""
    selector_label: str = ""
    pass_id: str = ""
    selection_evidence: str = ""
    reason: str = ""
    submitted_kernels: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation), "selector_label": encode(self.selector_label),
            "pass_id": encode(self.pass_id), "selection_evidence": encode(self.selection_evidence), "reason": encode(self.reason),
            "submitted_kernels": encode(self.submitted_kernels),
        }

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation), "kind": encode(self.selector_label),
            "pass_id": encode(self.pass_id), "basis": encode(self.selection_evidence), "reason": encode(self.reason),
            "submitted_kernels": encode(self.submitted_kernels),
        }

@dataclass(frozen=True, slots=True)
class RequestTokenCount:
    """Token cardinality for one request."""
    request_id: str
    tokens: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"request_id": encode(self.request_id), "tokens": encode(self.tokens)}

@dataclass(frozen=True, slots=True)
class LogicalMatrixGeometry:
    """Matrix dimensions and grouped-matrix counts."""
    m: int
    n: int
    k: int
    group_rows: tuple[int, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "m": encode(self.m), "n": encode(self.n), "k": encode(self.k),
            "group_rows": encode(self.group_rows),
        }

@dataclass(frozen=True, slots=True)
class LogicalOpAttributes:
    """Logical operator facts outside the algebraic union."""
    block_size: Slot[int] = EMPTY_SLOT
    k: Slot[int] = EMPTY_SLOT
    sequence_length: Slot[int] = EMPTY_SLOT
    max_n: Slot[int] = EMPTY_SLOT
    abi_ordinal: Slot[int] = EMPTY_SLOT
    count: Slot[int] = EMPTY_SLOT
    destination_stride_bytes: Slot[int] = EMPTY_SLOT
    dim: Slot[int] = EMPTY_SLOT
    elements: Slot[int] = EMPTY_SLOT
    group_list_type: Slot[int | Literal["cumsum", "count", "none", "key_value"]] = EMPTY_SLOT
    group_type: Slot[int] = EMPTY_SLOT
    hc_mult: Slot[int] = EMPTY_SLOT
    hidden_size: Slot[int] = EMPTY_SLOT
    history_tokens: Slot[int] = EMPTY_SLOT
    iteration_attention_join_rows: Slot[int] = EMPTY_SLOT
    kv_plane_count: Slot[int] = EMPTY_SLOT
    num_experts: Slot[int] = EMPTY_SLOT
    offset: Slot[int] = EMPTY_SLOT
    qk_rope_head_dim: Slot[int] = EMPTY_SLOT
    query_copies: Slot[int] = EMPTY_SLOT
    root_elements: Slot[int] = EMPTY_SLOT
    sequence_count: Slot[int] = EMPTY_SLOT
    shared_experts_per_rank: Slot[int] = EMPTY_SLOT
    sparse_mode: Slot[int] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    world_size: Slot[int] = EMPTY_SLOT
    sample_probabilistic: Slot[bool] = EMPTY_SLOT
    bias: Slot[bool] = EMPTY_SLOT
    causal: Slot[bool] = EMPTY_SLOT
    external: Slot[bool] = EMPTY_SLOT
    has_active_mask: Slot[bool] = EMPTY_SLOT
    has_atten_mask: Slot[bool] = EMPTY_SLOT
    has_bias: Slot[bool] = EMPTY_SLOT
    has_kpool_indexer: Slot[bool] = EMPTY_SLOT
    hbm_materialized: Slot[bool] = EMPTY_SLOT
    is_act_and_mul: Slot[bool] = EMPTY_SLOT
    not_a_payload_value: Slot[bool] = EMPTY_SLOT
    out_int32: Slot[bool] = EMPTY_SLOT
    producer_unresolved: Slot[bool] = EMPTY_SLOT
    sfa_dcp_active: Slot[bool] = EMPTY_SLOT
    state: Slot[bool] = EMPTY_SLOT
    view: Slot[bool] = EMPTY_SLOT
    transpose_a: Slot[bool] = EMPTY_SLOT
    transpose_b: Slot[bool] = EMPTY_SLOT
    expert_bank: Slot[str] = EMPTY_SLOT
    abi_role: Slot[op_enums.AbiRole] = EMPTY_SLOT
    activation_kind: Slot[op_enums.ActivationKind] = EMPTY_SLOT
    cache_kind: Slot[op_enums.CacheKind] = EMPTY_SLOT
    cache_store_kind: Slot[op_enums.CacheStoreKind] = EMPTY_SLOT
    barrier_role: Slot[op_enums.BarrierRole] = EMPTY_SLOT
    state_obligation_planes: tuple[op_enums.StateObligationPlane, ...] = ()
    channel_quantization_sha256: Slot[str] = EMPTY_SLOT
    comm_quant_mode: Slot[int] = EMPTY_SLOT
    draft_quant_mode: Slot[op_enums.LinearQuantMethod] = EMPTY_SLOT
    dispatch_quant_mode: Slot[int] = EMPTY_SLOT
    fa_quant_mode: Slot[op_enums.FaQuantMode] = EMPTY_SLOT
    group: Slot[str] = EMPTY_SLOT
    input_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    layout_source: Slot[op_enums.LayoutSource] = EMPTY_SLOT
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT
    materialization_reason: Slot[op_enums.MaterializationReason] = EMPTY_SLOT
    native_kind: Slot[SymbolName] = EMPTY_SLOT
    norm_gamma_runtime_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    parameter: Slot[str] = EMPTY_SLOT
    producer_basis: Slot[op_enums.ProducerBasis] = EMPTY_SLOT
    program_kind: Slot[op_enums.ProgramKind] = EMPTY_SLOT
    reduction_kind: Slot[op_enums.ReductionKind] = EMPTY_SLOT
    shape_basis: Slot[op_enums.ShapeBasis] = EMPTY_SLOT
    norm_caller_weight_offset: Slot[float] = EMPTY_SLOT
    norm_weight_offset: Slot[float] = EMPTY_SLOT
    comm_dtype: Slot[DTypeCode] = EMPTY_SLOT
    norm_weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    prefill_kv_handoff_dtype: Slot[DTypeCode] = EMPTY_SLOT
    weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT
    kv_pointwise_kind: Slot[KvPointwiseKind] = EMPTY_SLOT
    source: Slot[DeclarationSource] = EMPTY_SLOT
    declared_contract: Slot[str] = EMPTY_SLOT
    matrix_geometry: Slot[LogicalMatrixGeometry] = EMPTY_SLOT
    source_views: tuple[TensorGeometry, ...] = ()
    input_names: tuple[str, ...] = ()
    commit_versions: tuple[int, ...] = ()
    root_storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    destination_stage: Slot[int] = EMPTY_SLOT
    ep: Slot[int] = EMPTY_SLOT
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    head_dim: Slot[int] = EMPTY_SLOT
    local_q_heads: Slot[int] = EMPTY_SLOT
    num_tokens: Slot[int] = EMPTY_SLOT
    group_axis: Slot[AxisName] = EMPTY_SLOT
    kv_dtype: Slot[DTypeCode] = EMPTY_SLOT
    megamoe_geometry_eligible: Slot[bool] = EMPTY_SLOT
    projection_role: Slot[OpFamilyId] = EMPTY_SLOT
    selection_index_read_bytes: Slot[float] = EMPTY_SLOT
    vocab_size: Slot[int] = EMPTY_SLOT
    attention_local_pairs: Slot[int] = EMPTY_SLOT
    abi: Slot[LogicalAbiDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi": encode(self.abi),
            "destination_stage": encode(self.destination_stage), "ep": encode(self.ep),
            "enable_fused_mc2": encode(self.enable_fused_mc2), "head_dim": encode(self.head_dim),
            "local_q_heads": encode(self.local_q_heads), "num_tokens": encode(self.num_tokens),
            "group_axis": encode(self.group_axis), "kv_dtype": encode(self.kv_dtype),
            "megamoe_geometry_eligible": encode(self.megamoe_geometry_eligible),
            "projection_role": encode(self.projection_role),
            "selection_index_read_bytes": encode(self.selection_index_read_bytes),
            "block_size": encode(self.block_size), "k": encode(self.k),
            "sequence_length": encode(self.sequence_length), "max_n": encode(self.max_n),
            "abi_ordinal": encode(self.abi_ordinal), "count": encode(self.count),
            "destination_stride_bytes": encode(self.destination_stride_bytes), "dim": encode(self.dim),
            "elements": encode(self.elements), "group_list_type": encode(self.group_list_type),
            "group_type": encode(self.group_type), "hc_mult": encode(self.hc_mult),
            "hidden_size": encode(self.hidden_size), "history_tokens": encode(self.history_tokens),
            "iteration_attention_join_rows": encode(self.iteration_attention_join_rows),
            "kv_plane_count": encode(self.kv_plane_count), "num_experts": encode(self.num_experts),
            "offset": encode(self.offset), "qk_rope_head_dim": encode(self.qk_rope_head_dim),
            "query_copies": encode(self.query_copies), "root_elements": encode(self.root_elements),
            "sequence_count": encode(self.sequence_count),
            "shared_experts_per_rank": encode(self.shared_experts_per_rank),
            "sparse_mode": encode(self.sparse_mode), "top_k": encode(self.top_k),
            "world_size": encode(self.world_size),
            "sample_probabilistic": encode(self.sample_probabilistic), "bias": encode(self.bias),
            "causal": encode(self.causal), "external": encode(self.external),
            "has_active_mask": encode(self.has_active_mask), "has_atten_mask": encode(self.has_atten_mask),
            "has_bias": encode(self.has_bias), "has_kpool_indexer": encode(self.has_kpool_indexer),
            "hbm_materialized": encode(self.hbm_materialized),
            "is_act_and_mul": encode(self.is_act_and_mul),
            "not_a_payload_value": encode(self.not_a_payload_value), "out_int32": encode(self.out_int32),
            "producer_unresolved": encode(self.producer_unresolved),
            "sfa_dcp_active": encode(self.sfa_dcp_active), "state": encode(self.state),
            "view": encode(self.view), "transpose_a": encode(self.transpose_a),
            "transpose_b": encode(self.transpose_b), "expert_bank": encode(self.expert_bank),
            "abi_role": encode(self.abi_role), "activation_kind": encode(self.activation_kind),
            "cache_kind": encode(self.cache_kind), "cache_store_kind": encode(self.cache_store_kind),
            "barrier_role": encode(self.barrier_role), "state_obligation_planes": encode(self.state_obligation_planes),
            "channel_quantization_sha256": encode(self.channel_quantization_sha256), "comm_quant_mode": encode(self.comm_quant_mode),
            "draft_quant_mode": encode(self.draft_quant_mode), "dispatch_quant_mode": encode(self.dispatch_quant_mode),
            "fa_quant_mode": encode(self.fa_quant_mode), "group": encode(self.group),
            "input_layout": encode(self.input_layout), "layout_source": encode(self.layout_source),
            "linear_role": encode(self.linear_role),
            "materialization_reason": encode(self.materialization_reason),
            "native_kind": encode(self.native_kind),
            "norm_gamma_runtime_format": encode(self.norm_gamma_runtime_format),
            "parameter": encode(self.parameter), "producer_basis": encode(self.producer_basis),
            "program_kind": encode(self.program_kind), "reduction_kind": encode(self.reduction_kind),
            "shape_basis": encode(self.shape_basis),
            "norm_caller_weight_offset": encode(self.norm_caller_weight_offset),
            "norm_weight_offset": encode(self.norm_weight_offset), "comm_dtype": encode(self.comm_dtype),
            "norm_weight_dtype": encode(self.norm_weight_dtype),
            "prefill_kv_handoff_dtype": encode(self.prefill_kv_handoff_dtype),
            "weight_dtype": encode(self.weight_dtype), "speculative_role": encode(self.speculative_role),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind), "source": encode(self.source),
            "declared_contract": encode(self.declared_contract),
            "matrix_geometry": encode(self.matrix_geometry), "source_views": encode(self.source_views),
            "input_names": encode(self.input_names), "commit_versions": encode(self.commit_versions),
            "root_storage_shape": encode(self.root_storage_shape), "vocab_size": encode(self.vocab_size),
            "attention_local_pairs": encode(self.attention_local_pairs),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.abi), wire(self.destination_stage), wire(self.ep), wire(self.enable_fused_mc2), wire(self.head_dim),
            wire(self.local_q_heads), wire(self.num_tokens), wire(self.group_axis), wire(self.kv_dtype),
            wire(self.megamoe_geometry_eligible), wire(self.projection_role), wire(self.selection_index_read_bytes), wire(self.block_size),
            wire(self.k), wire(self.sequence_length), wire(self.max_n), wire(self.abi_ordinal), wire(self.count),
            wire(self.destination_stride_bytes), wire(self.dim), wire(self.elements), wire(self.group_list_type), wire(self.group_type),
            wire(self.hc_mult), wire(self.hidden_size), wire(self.history_tokens), wire(self.iteration_attention_join_rows),
            wire(self.kv_plane_count), wire(self.num_experts), wire(self.offset), wire(self.qk_rope_head_dim), wire(self.query_copies),
            wire(self.root_elements), wire(self.sequence_count), wire(self.shared_experts_per_rank), wire(self.sparse_mode),
            wire(self.top_k), wire(self.world_size), wire(self.sample_probabilistic), wire(self.bias), wire(self.causal),
            wire(self.external), wire(self.has_active_mask), wire(self.has_atten_mask), wire(self.has_bias), wire(self.has_kpool_indexer),
            wire(self.hbm_materialized), wire(self.is_act_and_mul), wire(self.not_a_payload_value), wire(self.out_int32),
            wire(self.producer_unresolved), wire(self.sfa_dcp_active), wire(self.state), wire(self.view), wire(self.transpose_a),
            wire(self.transpose_b), wire(self.expert_bank), wire(self.abi_role), wire(self.activation_kind),
            wire(self.cache_kind), wire(self.cache_store_kind), wire(self.barrier_role), wire(self.state_obligation_planes),
            wire(self.channel_quantization_sha256), wire(self.comm_quant_mode), wire(self.draft_quant_mode), wire(self.dispatch_quant_mode),
            wire(self.fa_quant_mode), wire(self.group), wire(self.input_layout), wire(self.layout_source), wire(self.linear_role),
            wire(self.materialization_reason), wire(self.native_kind), wire(self.norm_gamma_runtime_format), wire(self.parameter),
            wire(self.producer_basis), wire(self.program_kind), wire(self.reduction_kind), wire(self.shape_basis),
            wire(self.norm_caller_weight_offset), wire(self.norm_weight_offset), wire(self.comm_dtype), wire(self.norm_weight_dtype),
            wire(self.prefill_kv_handoff_dtype), wire(self.weight_dtype), wire(self.speculative_role), wire(self.kv_pointwise_kind),
            wire(self.source), wire(self.declared_contract), wire(self.matrix_geometry), wire(self.source_views), wire(self.input_names),
            wire(self.commit_versions), wire(self.root_storage_shape), wire(self.vocab_size), wire(self.attention_local_pairs),
        )


EMPTY_LOGICAL_OP_ATTRIBUTES = LogicalOpAttributes()

@dataclass(frozen=True, slots=True)
class FragmentQuantScale:
    """One native quant scale operand and its packing geometry."""
    port: PortName
    dtype: Slot[DTypeCode] = EMPTY_SLOT
    shape: Slot[tuple[int, ...]] = EMPTY_SLOT
    group_size: Slot[int] = EMPTY_SLOT
    storage_bytes: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "port": encode(self.port), "dtype": encode(self.dtype), "shape": encode(self.shape),
            "group_size": encode(self.group_size), "storage_bytes": encode(self.storage_bytes),
        }

@dataclass(frozen=True, slots=True)
class FragmentComponentOffset:
    """Named tensor component at a byte offset."""
    component: PortName
    offset_bytes: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"component": encode(self.component), "offset_bytes": encode(self.offset_bytes)}

@dataclass(frozen=True, slots=True)
class FragmentRequestSpans:
    """Positions for one request's KV span, in native order."""
    positions: tuple[int, ...] = ()
    spans: tuple[IntSpan, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"positions": encode(self.positions), "spans": encode(self.spans)}

@dataclass(frozen=True, slots=True)
class FragmentSemantics(FragmentSemanticFields):
    """Typed semantic quantities, operand facts, and cache facts carried by a fragment."""
    cache_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    cache_mode: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    ckvkr_repo_mode: Slot[op_enums.RepoMode] = EMPTY_SLOT
    dispatch: Slot[str] = EMPTY_SLOT
    implementation: Slot[str] = EMPTY_SLOT
    kv_condition: Slot[op_enums.KvCondition] = EMPTY_SLOT
    kv_owner: Slot[str] = EMPTY_SLOT
    kv_owner_source: Slot[op_enums.KvOwnerSource] = EMPTY_SLOT
    kv_producer: Slot[str] = EMPTY_SLOT
    kv_split_source: Slot[op_enums.KvSplitSource] = EMPTY_SLOT
    kv_storage: Slot[op_enums.KvStorage] = EMPTY_SLOT
    layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    native_kind: Slot[SymbolName] = EMPTY_SLOT
    output_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    program_recipe: Slot[str] = EMPTY_SLOT
    quant_scale_repo_mode: Slot[op_enums.RepoMode] = EMPTY_SLOT
    query_format: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    query_layout: Slot[op_enums.TensorLayout] = EMPTY_SLOT
    retained_kv_capacity_owner: Slot[op_enums.KvCapacityOwner] = EMPTY_SLOT
    retained_kv_layout: Slot[op_enums.RetainedKvLayout] = EMPTY_SLOT
    cache_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dtype: Slot[DTypeCode] = EMPTY_SLOT
    latent_dtype: Slot[DTypeCode] = EMPTY_SLOT
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    page_table_dtype: Slot[DTypeCode] = EMPTY_SLOT
    query_dtype: Slot[DTypeCode] = EMPTY_SLOT
    rope_dtype: Slot[DTypeCode] = EMPTY_SLOT
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    kv_output: Slot[PortName] = EMPTY_SLOT
    output_alias: Slot[PortName] = EMPTY_SLOT
    source: Slot[DeclarationSource] = EMPTY_SLOT
    kv_span: tuple[FragmentRequestSpans, ...] = ()
    component_offsets: tuple[FragmentComponentOffset, ...] = ()
    page_entries: Slot[int] = EMPTY_SLOT
    quant_scales: tuple[FragmentQuantScale, ...] = ()
    position_ranges: tuple[IntSpan, ...] = ()
    contexts: tuple[int, ...] = ()
    kv_lengths: tuple[int, ...] = ()
    page_counts: tuple[int, ...] = ()
    kv_request_ids: tuple[str, ...] = ()
    unresolved_fields: tuple[str, ...] = ()
    execution: Slot[FragmentExecutionDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "execution": encode(self.execution),
            "active_sequence_count": encode(self.active_sequence_count),
            "effective_kv_splits": encode(self.effective_kv_splits), "group_size": encode(self.group_size),
            "inactive_sequence_kv_length": encode(self.inactive_sequence_kv_length),
            "kv_cache_quant_mode": encode(self.kv_cache_quant_mode),
            "kv_request_rank": encode(self.kv_request_rank), "kv_version": encode(self.kv_version),
            "latent_width": encode(self.latent_width), "logical_heads": encode(self.logical_heads),
            "native_query_capacity": encode(self.native_query_capacity),
            "page_size": encode(self.page_size), "physical_heads": encode(self.physical_heads),
            "query_group_size": encode(self.query_group_size),
            "retained_kv_rows": encode(self.retained_kv_rows), "rope_width": encode(self.rope_width),
            "rows": encode(self.rows), "attention_scale": encode(self.attention_scale),
            "payload_bytes": encode(self.payload_bytes), "rope_bytes": encode(self.rope_bytes),
            "row_bytes": encode(self.row_bytes), "scale_bytes": encode(self.scale_bytes),
            "branch": encode(self.branch), "cache_layout": encode(self.cache_layout),
            "cache_mode": encode(self.cache_mode), "ckvkr_repo_mode": encode(self.ckvkr_repo_mode),
            "dispatch": encode(self.dispatch), "implementation": encode(self.implementation),
            "kv_condition": encode(self.kv_condition), "kv_owner": encode(self.kv_owner),
            "kv_owner_source": encode(self.kv_owner_source), "kv_producer": encode(self.kv_producer),
            "kv_split_source": encode(self.kv_split_source), "kv_storage": encode(self.kv_storage),
            "layout": encode(self.layout), "native_kind": encode(self.native_kind),
            "output_layout": encode(self.output_layout), "program_recipe": encode(self.program_recipe),
            "quant_scale_repo_mode": encode(self.quant_scale_repo_mode),
            "query_format": encode(self.query_format), "query_layout": encode(self.query_layout),
            "retained_kv_capacity_owner": encode(self.retained_kv_capacity_owner),
            "retained_kv_layout": encode(self.retained_kv_layout), "cache_dtype": encode(self.cache_dtype),
            "dtype": encode(self.dtype), "latent_dtype": encode(self.latent_dtype),
            "output_dtype": encode(self.output_dtype), "page_table_dtype": encode(self.page_table_dtype),
            "query_dtype": encode(self.query_dtype), "rope_dtype": encode(self.rope_dtype),
            "scale_dtype": encode(self.scale_dtype), "kv_output": encode(self.kv_output),
            "output_alias": encode(self.output_alias), "source": encode(self.source),
            "kv_span": encode(self.kv_span), "component_offsets": encode(self.component_offsets),
            "page_entries": encode(self.page_entries), "quant_scales": encode(self.quant_scales),
            "position_ranges": encode(self.position_ranges), "contexts": encode(self.contexts),
            "kv_lengths": encode(self.kv_lengths), "page_counts": encode(self.page_counts),
            "kv_request_ids": encode(self.kv_request_ids),
            "unresolved_fields": encode(self.unresolved_fields),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.execution), wire(self.active_sequence_count), wire(self.effective_kv_splits),
            wire(self.group_size), wire(self.inactive_sequence_kv_length), wire(self.kv_cache_quant_mode),
            wire(self.kv_request_rank), wire(self.kv_version), wire(self.latent_width), wire(self.logical_heads),
            wire(self.native_query_capacity), wire(self.page_size), wire(self.physical_heads),
            wire(self.query_group_size), wire(self.retained_kv_rows), wire(self.rope_width), wire(self.rows),
            wire(self.attention_scale), wire(self.payload_bytes), wire(self.rope_bytes), wire(self.row_bytes),
            wire(self.scale_bytes), wire(self.branch), wire(self.cache_layout), wire(self.cache_mode),
            wire(self.ckvkr_repo_mode), wire(self.dispatch), wire(self.implementation), wire(self.kv_condition),
            wire(self.kv_owner), wire(self.kv_owner_source), wire(self.kv_producer), wire(self.kv_split_source),
            wire(self.kv_storage), wire(self.layout), wire(self.native_kind), wire(self.output_layout),
            wire(self.program_recipe), wire(self.quant_scale_repo_mode), wire(self.query_format),
            wire(self.query_layout), wire(self.retained_kv_capacity_owner), wire(self.retained_kv_layout),
            wire(self.cache_dtype), wire(self.dtype), wire(self.latent_dtype), wire(self.output_dtype),
            wire(self.page_table_dtype), wire(self.query_dtype), wire(self.rope_dtype), wire(self.scale_dtype),
            wire(self.kv_output), wire(self.output_alias), wire(self.source), wire(self.kv_span),
            wire(self.component_offsets), wire(self.page_entries), wire(self.quant_scales),
            wire(self.position_ranges), wire(self.contexts), wire(self.kv_lengths), wire(self.page_counts),
            wire(self.kv_request_ids), wire(self.unresolved_fields),
        )


EMPTY_FRAGMENT_SEMANTICS = FragmentSemantics()
_cache_canonical_defaults(EMPTY_FRAGMENT_SEMANTICS)

@dataclass(frozen=True, slots=True)
class NativeCallDeclaration:
    """Selected native ABI and its declared tensor views."""
    abi_id: Slot[str] = EMPTY_SLOT
    implementation: Slot[str] = EMPTY_SLOT
    caller: Slot[str] = EMPTY_SLOT
    recipe: Slot[str] = EMPTY_SLOT
    source: Slot[DeclarationSource] = EMPTY_SLOT
    selection: Slot[NativeSelection] = EMPTY_SLOT
    batch: Slot[int] = EMPTY_SLOT
    query_rows: Slot[int] = EMPTY_SLOT
    kv_rows: Slot[int] = EMPTY_SLOT
    block_size: Slot[int] = EMPTY_SLOT
    pointer_stable: Slot[bool] = EMPTY_SLOT
    inputs: tuple[TensorGeometry, ...] = ()
    outputs: tuple[TensorGeometry, ...] = ()
    native_kinds: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "batch": encode(self.batch), "query_rows": encode(self.query_rows), "kv_rows": encode(self.kv_rows),
            "block_size": encode(self.block_size), "pointer_stable": encode(self.pointer_stable),
            "abi_id": encode(self.abi_id), "implementation": encode(self.implementation),
            "caller": encode(self.caller), "recipe": encode(self.recipe), "source": encode(self.source),
            "selection": encode(self.selection), "inputs": encode(self.inputs),
            "outputs": encode(self.outputs), "native_kinds": encode(self.native_kinds),
        }

@dataclass(frozen=True, slots=True)
class StructureMembership:
    """Membership and boundary ownership in one structural subgraph."""
    key: str
    role: Slot[op_enums.StructureRole] = EMPTY_SLOT
    block: Slot[op_enums.StructureBlock] = EMPTY_SLOT
    kind: Slot[op_enums.StructureKind] = EMPTY_SLOT
    member_ids: tuple[NodeId, ...] = ()
    input_ports: tuple[PortName, ...] = ()
    output_ports: tuple[PortName, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "key": encode(self.key), "role": encode(self.role), "block": encode(self.block),
            "kind": encode(self.kind), "member_ids": encode(self.member_ids),
            "input_ports": encode(self.input_ports), "output_ports": encode(self.output_ports),
        }

@dataclass(frozen=True, slots=True)
class NativeFeatureReport:
    """Feature selection outcome with named reason and affected implementations."""
    track: Slot[op_enums.SourceTrack] = EMPTY_SLOT
    scope: Slot[op_enums.MemoryScope] = EMPTY_SLOT
    reason: Slot[op_enums.FeatureStatus] = EMPTY_SLOT
    enabled_features: tuple[str, ...] = ()
    disabled_features: tuple[str, ...] = ()
    rejected_features: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "track": encode(self.track), "scope": encode(self.scope), "reason": encode(self.reason),
            "enabled_features": encode(self.enabled_features),
            "disabled_features": encode(self.disabled_features),
            "rejected_features": encode(self.rejected_features),
        }

@dataclass(frozen=True, slots=True)
class AttentionIndexGeometry:
    """Sparse attention index and selected-key geometry."""
    query_rows: Slot[int] = EMPTY_SLOT
    context_rows: Slot[int] = EMPTY_SLOT
    logical_heads: Slot[int] = EMPTY_SLOT
    physical_heads: Slot[int] = EMPTY_SLOT
    head_dim: Slot[int] = EMPTY_SLOT
    index_width: Slot[int] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    key_block_size: Slot[int] = EMPTY_SLOT
    context_partitions: Slot[int] = EMPTY_SLOT
    score_shards: Slot[int] = EMPTY_SLOT
    valid_tokens: Slot[int] = EMPTY_SLOT
    candidate_filter: Slot[bool] = EMPTY_SLOT
    sharded_indexer: Slot[bool] = EMPTY_SLOT
    kv_lengths: tuple[int, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "query_rows": encode(self.query_rows), "context_rows": encode(self.context_rows),
            "logical_heads": encode(self.logical_heads), "physical_heads": encode(self.physical_heads),
            "head_dim": encode(self.head_dim), "index_width": encode(self.index_width),
            "top_k": encode(self.top_k), "key_block_size": encode(self.key_block_size),
            "context_partitions": encode(self.context_partitions),
            "score_shards": encode(self.score_shards), "valid_tokens": encode(self.valid_tokens),
            "candidate_filter": encode(self.candidate_filter),
            "sharded_indexer": encode(self.sharded_indexer), "kv_lengths": encode(self.kv_lengths),
        }

@dataclass(frozen=True, slots=True)
class MatrixProjectionGeometry:
    """Matrix extents and the declared projection groups."""
    m: Slot[int] = EMPTY_SLOT
    n: Slot[int] = EMPTY_SLOT
    k: Slot[int] = EMPTY_SLOT
    group_size: Slot[int] = EMPTY_SLOT
    rows: Slot[int] = EMPTY_SLOT
    local_heads: Slot[int] = EMPTY_SLOT
    physical_heads: Slot[int] = EMPTY_SLOT
    logical_heads: Slot[int] = EMPTY_SLOT
    dtype: Slot[DTypeCode] = EMPTY_SLOT
    group_rows: tuple[int, ...] = ()
    transpose_a: Slot[bool] = EMPTY_SLOT
    transpose_b: Slot[bool] = EMPTY_SLOT
    expert_bank: Slot[str] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "m": encode(self.m), "n": encode(self.n), "k": encode(self.k),
            "group_size": encode(self.group_size), "rows": encode(self.rows),
            "local_heads": encode(self.local_heads), "physical_heads": encode(self.physical_heads),
            "logical_heads": encode(self.logical_heads), "dtype": encode(self.dtype),
            "group_rows": encode(self.group_rows), "transpose_a": encode(self.transpose_a),
            "transpose_b": encode(self.transpose_b), "expert_bank": encode(self.expert_bank),
        }

@dataclass(frozen=True, slots=True)
class AssignmentCounts:
    """MoE assignment row for one source rank or one expert partition."""
    index: int
    counts: tuple[int, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"index": encode(self.index), "counts": encode(self.counts)}

@dataclass(frozen=True, slots=True)
class ExpertAssignmentLedger:
    """Integer source and destination counts before transport costing."""

    basis: Literal[
        "forced_balanced_integer_counts",
        "source_force_eplb_masked_integer_counts",
        "continuous_balanced_integer_counts",
        "grouped_balanced_integer_counts",
        "explicit_token_routing_integer",
    ]
    global_tokens: int
    global_expert_rows: tuple[int, ...]
    local_expert_rows: tuple[int, ...]
    rank_assignment_rows: tuple[int, ...]
    expert_placement: Literal["strided_ep", "contiguous_ep", "explicit"]
    communication_assumption: Literal[
        "uniform_peer_payload",
        "source_cursor_and_active_mask_exact_integer_matrix",
        "continuous_cursor_exact_integer_matrix",
        "grouped_token_destination_exact_matrix",
        "integer_token_source_to_physical_ep_destination",
    ]
    shortcut_expert_rows: tuple[int, ...] = ()
    rank_expert_rows: tuple[tuple[int, ...], ...] = ()
    peer_assignment_rows: tuple[tuple[int, ...], ...] = ()
    valid_token_rank_counts: tuple[int, ...] = ()
    allocated_global_tokens: Slot[int] = EMPTY_SLOT

    @property
    def matrix_groups(self) -> int:
        return sum(count > 0 for count in self.local_expert_rows)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "basis": encode(self.basis), "global_tokens": encode(self.global_tokens),
            "global_expert_rows": encode(self.global_expert_rows), "local_expert_rows": encode(self.local_expert_rows),
            "rank_assignment_rows": encode(self.rank_assignment_rows), "expert_placement": encode(self.expert_placement),
            "communication_assumption": encode(self.communication_assumption),
            "shortcut_expert_rows": encode(self.shortcut_expert_rows), "rank_expert_rows": encode(self.rank_expert_rows),
            "peer_assignment_rows": encode(self.peer_assignment_rows), "valid_token_rank_counts": encode(self.valid_token_rank_counts),
            "allocated_global_tokens": encode(self.allocated_global_tokens),
        }

@dataclass(frozen=True, slots=True)
class MoeTransportGeometry:
    """Selected transport route and its rank-local geometry."""
    kind: Slot[op_enums.MoeTransportKind] = EMPTY_SLOT
    selection: Slot[op_enums.SelectionMode] = EMPTY_SLOT
    role: Slot[op_enums.MoeTransportRole] = EMPTY_SLOT
    route_dtype: Slot[op_enums.NumericFormat] = EMPTY_SLOT
    ep_rank: Slot[int] = EMPTY_SLOT
    world_size: Slot[int] = EMPTY_SLOT
    logical_rows: Slot[int] = EMPTY_SLOT
    physical_rows: Slot[int] = EMPTY_SLOT
    width: Slot[int] = EMPTY_SLOT
    top_k: Slot[int] = EMPTY_SLOT
    row_bytes: Slot[int] = EMPTY_SLOT
    effective_enable_fused_mc2: Slot[int] = EMPTY_SLOT
    route_reverse: Slot[bool] = EMPTY_SLOT
    use_active_mask: Slot[bool] = EMPTY_SLOT
    assignments: tuple[AssignmentCounts, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kind": encode(self.kind), "selection": encode(self.selection), "role": encode(self.role),
            "route_dtype": encode(self.route_dtype), "ep_rank": encode(self.ep_rank),
            "world_size": encode(self.world_size), "logical_rows": encode(self.logical_rows),
            "physical_rows": encode(self.physical_rows), "width": encode(self.width),
            "top_k": encode(self.top_k), "row_bytes": encode(self.row_bytes),
            "effective_enable_fused_mc2": encode(self.effective_enable_fused_mc2),
            "route_reverse": encode(self.route_reverse), "use_active_mask": encode(self.use_active_mask),
            "assignments": encode(self.assignments),
        }

@dataclass(frozen=True, slots=True)
class FusionBoundaryDeclaration:
    """Contraction identity and exact ordered source occurrences."""
    implementation: Slot[str] = EMPTY_SLOT
    native: Slot[SymbolName] = EMPTY_SLOT
    replaced_occurrences: tuple[str, ...] = ()
    external_outputs: tuple[str, ...] = ()
    input_ports: tuple[PortName, ...] = ()
    output_ports: tuple[PortName, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "implementation": encode(self.implementation), "native": encode(self.native),
            "replaced_occurrences": encode(self.replaced_occurrences),
            "external_outputs": encode(self.external_outputs), "input_ports": encode(self.input_ports),
            "output_ports": encode(self.output_ports),
        }

@dataclass(frozen=True, slots=True)
class KernelGroupBuffer:
    buffer_id: str
    pool: str
    bytes: float
    units: tuple[int, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"buffer_id": encode(self.buffer_id), "pool": encode(self.pool),
                "bytes": encode(self.bytes), "units": encode(self.units)}

@dataclass(frozen=True, slots=True)
class KernelGroupDeclaration:
    group_id: str
    kernel: SymbolName
    entry: bool
    exit: bool
    buffers: tuple[KernelGroupBuffer, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"group_id": encode(self.group_id), "kernel": encode(self.kernel),
                "entry": encode(self.entry), "exit": encode(self.exit), "buffers": encode(self.buffers)}

@dataclass(frozen=True, slots=True)
class FusionPhaseDeclaration:
    """One phase of a fused operation."""
    name: str
    family: Slot[OpFamilyId] = EMPTY_SLOT
    recipe: Slot[str] = EMPTY_SLOT
    source_id: Slot[NodeId] = EMPTY_SLOT
    phase: Slot[op_enums.FusionPhase] = EMPTY_SLOT
    ordinal: Slot[int] = EMPTY_SLOT
    flops: Slot[float] = EMPTY_SLOT
    hbm_bytes: Slot[float] = EMPTY_SLOT
    vector_ops: Slot[float] = EMPTY_SLOT
    link_bytes: Slot[float] = EMPTY_SLOT
    shape: Slot[tuple[int, ...]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "name": encode(self.name), "family": encode(self.family), "recipe": encode(self.recipe),
            "source_id": encode(self.source_id), "phase": encode(self.phase),
            "ordinal": encode(self.ordinal), "flops": encode(self.flops),
            "hbm_bytes": encode(self.hbm_bytes), "vector_ops": encode(self.vector_ops),
            "link_bytes": encode(self.link_bytes), "shape": encode(self.shape),
        }

@dataclass(frozen=True, slots=True)
class FusionOriginScope:
    """Original operation and its source scope before contraction."""
    op_id: str
    scope: Slot[op_enums.FusionScope] = EMPTY_SLOT
    family: Slot[OpFamilyId] = EMPTY_SLOT
    recipe: Slot[str] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "op_id": encode(self.op_id), "scope": encode(self.scope), "family": encode(self.family),
            "recipe": encode(self.recipe),
        }

@dataclass(frozen=True, slots=True)
class OpOccurrenceRef:
    """Operator occurrence in a replica, stage and rank."""
    op_id: NodeId
    replica: Slot[int] = EMPTY_SLOT
    stage: Slot[int] = EMPTY_SLOT
    rank: Slot[int] = EMPTY_SLOT
    ordinal: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "op_id": encode(self.op_id), "replica": encode(self.replica), "stage": encode(self.stage),
            "rank": encode(self.rank), "ordinal": encode(self.ordinal),
        }

@dataclass(frozen=True, slots=True)
class RuntimeHardwareSupport:
    """Hardware support required by an implementation."""
    supported: Slot[bool] = EMPTY_SLOT
    native_supported: Slot[bool] = EMPTY_SLOT
    sku: Slot[str] = EMPTY_SLOT
    reason: Slot[op_enums.FeatureStatus] = EMPTY_SLOT
    providers: tuple[str, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "supported": encode(self.supported), "native_supported": encode(self.native_supported),
            "sku": encode(self.sku),
            "reason": encode(self.reason), "providers": encode(self.providers),
        }

@dataclass(frozen=True, slots=True)
class AttentionExecutionOptions:
    """Runtime choices for sparse and context-parallel attention."""
    dcp_indexer_sharded: Slot[bool] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    q_replicated: Slot[bool] = EMPTY_SLOT
    graph_capturable: Slot[bool] = EMPTY_SLOT
    backend: Slot[op_enums.TransportBackend] = EMPTY_SLOT
    indexer: Slot[op_enums.IndexKind] = EMPTY_SLOT
    cache_policy: Slot[op_enums.CachePolicy] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dcp_indexer_sharded": encode(self.dcp_indexer_sharded),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "q_replicated": encode(self.q_replicated), "graph_capturable": encode(self.graph_capturable),
            "backend": encode(self.backend), "indexer": encode(self.indexer),
            "cache_policy": encode(self.cache_policy),
        }

@dataclass(frozen=True, slots=True)
class MatrixEpilogueContract:
    """Scale work and broadcasting for the matrix's output epilogue."""
    row_scale_bytes: float = 0.0
    column_scale_bytes: float = 0.0
    operations_per_output: float = 0.0
    row_scale_broadcast: bool = False
    column_scale_broadcast: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "row_scale_bytes": encode(self.row_scale_bytes),
            "column_scale_bytes": encode(self.column_scale_bytes),
            "operations_per_output": encode(self.operations_per_output),
            "row_scale_broadcast": encode(self.row_scale_broadcast),
            "column_scale_broadcast": encode(self.column_scale_broadcast),
        }

@dataclass(frozen=True, slots=True)
class PeerTrafficCell:
    """Directed bytes for a specific collective phase."""
    source: int
    destination: int
    payload_bytes: int
    phase: op_enums.CommStage
    protocol_bytes: int = 0
    frames: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "source": encode(self.source), "destination": encode(self.destination),
            "phase": encode(self.phase), "payload_bytes": encode(self.payload_bytes),
            "protocol_bytes": encode(self.protocol_bytes), "frames": encode(self.frames),
        }


