# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Orthogonal typed execution-override, offload, and media/engram policy contracts.

[Role] Define frozen L0 policy groups for cache geometry, offload budgets,
  execution overrides, LoRA, vision accounting, and media/engram inputs.
[Invariants] Strictly typed frozen dataclasses; zero ``dict <-> Case`` round-trip logic.
[Timeouts & Locks] Pure metadata records; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.feature_plan import (
    ArchFamilyCode,
    BindingOriginKind,
    CacheAllocatorKind,
    RuntimeKvPoolStorageKind,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionPolicy
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot

from .model_types import CachePageGroupSpec
from .runtime_receipt import KvTransferConfigOption, SparseKvOffloadOptions


@dataclass(frozen=True, slots=True)
class IndexCacheLayerGeometryEntry:
    """Typed per-layer index-cache page geometry entry."""

    layer_key: str
    manager_block_size: int = 0
    kernel_block_size: int = 0
    pages_per_manager_block: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kernel_block_size": encode(self.kernel_block_size),
            "layer_key": encode(self.layer_key),
            "manager_block_size": encode(self.manager_block_size),
            "pages_per_manager_block": encode(self.pages_per_manager_block),
        }


@dataclass(frozen=True, slots=True)
class IndexCachePageGeometrySpec:
    """Typed sparse index-cache page geometry declaration."""

    manager_block_size: int = 0
    default_kernel_block_size: int = 0
    pages_per_manager_block: int = 0
    layers: tuple[IndexCacheLayerGeometryEntry, ...] = ()

    def layer_for(self, layer_key: str) -> Slot[IndexCacheLayerGeometryEntry]:
        for entry in self.layers:
            if entry.layer_key == layer_key:
                return Slot.of(entry)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "default_kernel_block_size": encode(self.default_kernel_block_size),
            "layers": encode(self.layers),
            "manager_block_size": encode(self.manager_block_size),
            "pages_per_manager_block": encode(self.pages_per_manager_block),
        }


@dataclass(frozen=True, slots=True)
class LayerIntEntry:
    """Closed typed per-layer integer entry (e.g. per-layer row byte count)."""

    layer_index: int
    value: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layer_index": encode(self.layer_index),
            "value": encode(self.value),
        }


@dataclass(frozen=True, slots=True)
class RuntimeStartupMemoryProfile:
    """Closed typed worker startup HBM observation used for KV pool sizing."""

    total_hbm_bytes: int = 0
    peak_activation_bytes: int = 0
    non_torch_bytes: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "non_torch_bytes": encode(self.non_torch_bytes),
            "peak_activation_bytes": encode(self.peak_activation_bytes),
            "total_hbm_bytes": encode(self.total_hbm_bytes),
        }


@dataclass(frozen=True, slots=True)
class RuntimeOffloadSpec:
    """Closed typed host-DDR/SSD offload and prefetch declaration."""

    expert_offload_enabled: bool = False
    force_expert_offload: bool = False
    expert_ddr_ratio: float = 0.0
    weight_ddr_ratio: float = 0.0
    ddr_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_bw_util: Slot[float] = EMPTY_SLOT
    ddr_latency_us: Slot[float] = EMPTY_SLOT
    ssd_bw_gbps: Slot[float] = EMPTY_SLOT
    ssd_bw_util: Slot[float] = EMPTY_SLOT
    ssd_latency_us: Slot[float] = EMPTY_SLOT
    kvc_ddr_ratio: float = 0.0
    kvc_ssd_ratio: float = 0.0
    kvc_prefetch_version: str = ""
    mtp_ffn_hit_rate: float = 0.0
    mtp_kvc_hit_rate: float = 0.0
    ddr_h2d_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_d2h_bw_gbps: Slot[float] = EMPTY_SLOT
    ddr_h2d_bw_util: Slot[float] = EMPTY_SLOT
    ddr_d2h_bw_util: Slot[float] = EMPTY_SLOT
    ddr_h2d_latency_us: Slot[float] = EMPTY_SLOT
    ddr_d2h_latency_us: Slot[float] = EMPTY_SLOT
    kv_block_size: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "ddr_bw_gbps": encode(self.ddr_bw_gbps),
            "ddr_bw_util": encode(self.ddr_bw_util),
            "ddr_d2h_bw_gbps": encode(self.ddr_d2h_bw_gbps),
            "ddr_d2h_bw_util": encode(self.ddr_d2h_bw_util),
            "ddr_d2h_latency_us": encode(self.ddr_d2h_latency_us),
            "ddr_h2d_bw_gbps": encode(self.ddr_h2d_bw_gbps),
            "ddr_h2d_bw_util": encode(self.ddr_h2d_bw_util),
            "ddr_h2d_latency_us": encode(self.ddr_h2d_latency_us),
            "ddr_latency_us": encode(self.ddr_latency_us),
            "expert_ddr_ratio": encode(self.expert_ddr_ratio),
            "expert_offload_enabled": encode(self.expert_offload_enabled),
            "force_expert_offload": encode(self.force_expert_offload),
            "kv_block_size": encode(self.kv_block_size),
            "kvc_ddr_ratio": encode(self.kvc_ddr_ratio),
            "kvc_prefetch_version": encode(self.kvc_prefetch_version),
            "kvc_ssd_ratio": encode(self.kvc_ssd_ratio),
            "mtp_ffn_hit_rate": encode(self.mtp_ffn_hit_rate),
            "mtp_kvc_hit_rate": encode(self.mtp_kvc_hit_rate),
            "ssd_bw_gbps": encode(self.ssd_bw_gbps),
            "ssd_bw_util": encode(self.ssd_bw_util),
            "ssd_latency_us": encode(self.ssd_latency_us),
            "weight_ddr_ratio": encode(self.weight_ddr_ratio),
        }


@dataclass(frozen=True, slots=True)
class SparseKvOffloadBudgetSpec:
    """Closed typed sparse KV offload memory budget contract."""

    implementation: str = ""
    options: Slot[SparseKvOffloadOptions] = EMPTY_SLOT
    tp: int = 0
    tp_groups: tuple[tuple[int, ...], ...] = ()
    offload_layers: tuple[int, ...] = ()
    offload_layers_by_stage: tuple[tuple[int, ...], ...] = ()
    full_indexer_layers: tuple[int, ...] = ()
    shared_indexer_layers: tuple[int, ...] = ()
    kv_row_bytes: int = 0
    index_row_bytes: int = 0
    kv_row_bytes_by_layer: tuple[LayerIntEntry, ...] = ()
    index_row_bytes_by_layer: tuple[LayerIntEntry, ...] = ()
    block_size: int = 0
    topk_buffer_size: int = 0
    copy_sfa_pool_capacity: int = 0
    topk_buffer_rows: int = 0
    topk_buffer_width: int = 0
    topk_buffer_bytes_per_layer: int = 0
    lru_table_bytes_per_layer: int = 0
    slot_map_bytes_per_layer: int = 0
    static_npu_bytes_per_offload_layer: int = 0
    static_npu_bytes_per_stage_rank: Slot[tuple[float, ...]] = EMPTY_SLOT
    dram_pool_bytes_per_dp: int = 0
    dram_alignment_reserve_bytes: int = 0
    usable_dram_bytes_per_dp: int = 0
    usable_dram_bytes_per_layer: int = 0
    dram_block_bytes: int = 0
    dram_limit_blocks: int = 0
    dram_max_tokens_per_dp: int = 0
    workload_limit_blocks: int = 0
    active_npu_kv_layers: int = 0
    h2d_effective_bw_gbps: float = 0.0
    d2h_effective_bw_gbps: float = 0.0
    h2d_alpha_us: float = 0.0
    d2h_alpha_us: float = 0.0
    provenance: OpaqueProvenance = EMPTY_PROVENANCE

    def kv_row_bytes_for(self, layer_index: int) -> int:
        for entry in self.kv_row_bytes_by_layer:
            if entry.layer_index == layer_index:
                return entry.value
        return self.kv_row_bytes

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_npu_kv_layers": encode(self.active_npu_kv_layers),
            "block_size": encode(self.block_size),
            "copy_sfa_pool_capacity": encode(self.copy_sfa_pool_capacity),
            "d2h_alpha_us": encode(self.d2h_alpha_us),
            "d2h_effective_bw_gbps": encode(self.d2h_effective_bw_gbps),
            "dram_alignment_reserve_bytes": encode(self.dram_alignment_reserve_bytes),
            "dram_block_bytes": encode(self.dram_block_bytes),
            "dram_limit_blocks": encode(self.dram_limit_blocks),
            "dram_max_tokens_per_dp": encode(self.dram_max_tokens_per_dp),
            "dram_pool_bytes_per_dp": encode(self.dram_pool_bytes_per_dp),
            "full_indexer_layers": encode(self.full_indexer_layers),
            "h2d_alpha_us": encode(self.h2d_alpha_us),
            "h2d_effective_bw_gbps": encode(self.h2d_effective_bw_gbps),
            "implementation": encode(self.implementation),
            "index_row_bytes": encode(self.index_row_bytes),
            "index_row_bytes_by_layer": encode(self.index_row_bytes_by_layer),
            "kv_row_bytes": encode(self.kv_row_bytes),
            "kv_row_bytes_by_layer": encode(self.kv_row_bytes_by_layer),
            "lru_table_bytes_per_layer": encode(self.lru_table_bytes_per_layer),
            "offload_layers": encode(self.offload_layers),
            "offload_layers_by_stage": encode(self.offload_layers_by_stage),
            "options": encode(self.options),
            "provenance": encode(self.provenance),
            "shared_indexer_layers": encode(self.shared_indexer_layers),
            "slot_map_bytes_per_layer": encode(self.slot_map_bytes_per_layer),
            "static_npu_bytes_per_offload_layer": encode(self.static_npu_bytes_per_offload_layer),
            "static_npu_bytes_per_stage_rank": encode(self.static_npu_bytes_per_stage_rank),
            "topk_buffer_bytes_per_layer": encode(self.topk_buffer_bytes_per_layer),
            "topk_buffer_rows": encode(self.topk_buffer_rows),
            "topk_buffer_size": encode(self.topk_buffer_size),
            "topk_buffer_width": encode(self.topk_buffer_width),
            "tp": encode(self.tp),
            "tp_groups": encode(self.tp_groups),
            "usable_dram_bytes_per_dp": encode(self.usable_dram_bytes_per_dp),
            "usable_dram_bytes_per_layer": encode(self.usable_dram_bytes_per_layer),
            "workload_limit_blocks": encode(self.workload_limit_blocks),
        }


@dataclass(frozen=True, slots=True)
class RankTokenOwnerPartition:
    """Closed typed per-rank token ownership counts or [lo, hi) spans."""

    counts: tuple[int, ...] = ()
    spans: tuple[tuple[int, int], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "counts": encode(self.counts),
            "spans": encode(self.spans),
        }


@dataclass(frozen=True, slots=True)
class LoraRuntimeSpec:
    """Typed LoRA adapter runtime capacity declaration."""

    max_loras: int = 0
    max_lora_rank: int = 0
    active_loras: int = 0
    lora_dtype: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_loras": encode(self.active_loras),
            "lora_dtype": encode(self.lora_dtype),
            "max_lora_rank": encode(self.max_lora_rank),
            "max_loras": encode(self.max_loras),
        }


@dataclass(frozen=True, slots=True)
class VisionAccountingOverride:
    """Typed multimodal vision accounting override."""

    mode: str = ""
    include_vision_encoder: Slot[bool] = EMPTY_SLOT
    include_vision_weights: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "include_vision_encoder": encode(self.include_vision_encoder),
            "include_vision_weights": encode(self.include_vision_weights),
            "mode": encode(self.mode),
        }


@dataclass(frozen=True, slots=True)
class PdPoolSummarySpec:
    """Typed disaggregated prefill/decode pool summary."""

    prefill_instances: int = 0
    decode_instances: int = 0
    prefill_dp: int = 0
    decode_dp: int = 0
    transfer_mode: str = ""
    transport_kind: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "decode_dp": encode(self.decode_dp),
            "decode_instances": encode(self.decode_instances),
            "prefill_dp": encode(self.prefill_dp),
            "prefill_instances": encode(self.prefill_instances),
            "transfer_mode": encode(self.transfer_mode),
            "transport_kind": encode(self.transport_kind),
        }


@dataclass(frozen=True, slots=True)
class RecipeBindingOriginEntry:
    """One typed recipe-binding provenance record (``<section>.<name>`` -> origin)."""

    binding_key: str
    origin: BindingOriginKind

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "binding_key": encode(self.binding_key),
            "origin": encode(self.origin),
        }


@dataclass(frozen=True, slots=True)
class OperatorSelectionNoteEntry:
    """One deterministic operator-selection explanation entry."""

    family: str
    binding: str = ""
    native_kind: str = ""
    reason: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "binding": encode(self.binding),
            "family": encode(self.family),
            "native_kind": encode(self.native_kind),
            "reason": encode(self.reason),
        }


@dataclass(frozen=True, slots=True)
class OperatorSelectionSummarySpec:
    """Typed projection of selected native operator bindings and notes."""

    selected: tuple[OperatorSelectionNoteEntry, ...] = ()
    notes: tuple[OperatorSelectionNoteEntry, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "notes": encode(self.notes),
            "selected": encode(self.selected),
        }


@dataclass(frozen=True, slots=True)
class RuntimeExecutionOverrides:
    """Typed execution policy, binding provenance, cache, and memory overrides."""

    execution_policy: Slot[OpExecutionPolicy] = EMPTY_SLOT
    recipe_binding_origins: tuple[RecipeBindingOriginEntry, ...] = ()
    automatic_lowerings: tuple[str, ...] = ()
    operator_selection_summary: Slot[OperatorSelectionSummarySpec] = EMPTY_SLOT
    index_cache_page_geometry: Slot[IndexCachePageGeometrySpec] = EMPTY_SLOT
    lora: Slot[LoraRuntimeSpec] = EMPTY_SLOT
    vision_accounting: Slot[VisionAccountingOverride] = EMPTY_SLOT
    pd_pool_summary: Slot[PdPoolSummarySpec] = EMPTY_SLOT
    kv_cache_dtype: str = ""
    gbsa_cache_layout: str = ""
    cache_allocator: CacheAllocatorKind = ""
    kv_pool_storage: RuntimeKvPoolStorageKind = ""
    kv_cache_memory_bytes: Slot[int] = EMPTY_SLOT
    num_gpu_blocks_override: Slot[int] = EMPTY_SLOT
    handoff_tpot_ms: Slot[float] = EMPTY_SLOT
    startup_memory_profile: Slot[RuntimeStartupMemoryProfile] = EMPTY_SLOT
    offload: Slot[RuntimeOffloadSpec] = EMPTY_SLOT
    offload_policy: Slot[RuntimeOffloadSpec] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_weight_nz: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_nz: Slot[bool] = EMPTY_SLOT
    enable_mlapo: Slot[bool] = EMPTY_SLOT
    is_strided_kv_cache: bool = False
    kv_transfer_config: Slot[KvTransferConfigOption] = EMPTY_SLOT
    analytical_implementations: tuple[str, ...] = ()
    enable_eplb: bool = False
    redundant_experts_per_rank: int = 0
    sparse_kv_offload: bool = False
    sparse_kv_offload_budget: Slot[SparseKvOffloadBudgetSpec] = EMPTY_SLOT
    sparse_kv_offload_base_page_groups: Slot[tuple[CachePageGroupSpec, ...]] = EMPTY_SLOT
    attnres_shipping_arch: ArchFamilyCode = ""
    rank_token_owners: Slot[RankTokenOwnerPartition] = EMPTY_SLOT
    multistream_dsv4_dsa_overlap: Slot[bool] = EMPTY_SLOT
    resource_fusion: Slot[bool] = EMPTY_SLOT
    fuse_muls_add: Slot[bool] = EMPTY_SLOT
    collective_readiness: str = ""
    collective_participant_profile: str = ""

    def binding_origin_for(self, section: str, name: str) -> Slot[BindingOriginKind]:
        key = f"{section}.{name}"
        for entry in self.recipe_binding_origins:
            if entry.binding_key == key:
                return Slot.of(entry.origin)
        return EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "analytical_implementations": encode(self.analytical_implementations),
            "attnres_shipping_arch": encode(self.attnres_shipping_arch),
            "automatic_lowerings": encode(self.automatic_lowerings),
            "cache_allocator": encode(self.cache_allocator),
            "collective_participant_profile": encode(self.collective_participant_profile),
            "collective_readiness": encode(self.collective_readiness),
            "enable_eplb": encode(self.enable_eplb),
            "enable_mlapo": encode(self.enable_mlapo),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "enable_shared_expert_nz": encode(self.enable_shared_expert_nz),
            "enable_weight_nz": encode(self.enable_weight_nz),
            "execution_policy": encode(self.execution_policy),
            "fuse_muls_add": encode(self.fuse_muls_add),
            "gbsa_cache_layout": encode(self.gbsa_cache_layout),
            "handoff_tpot_ms": encode(self.handoff_tpot_ms),
            "index_cache_page_geometry": encode(self.index_cache_page_geometry),
            "is_strided_kv_cache": encode(self.is_strided_kv_cache),
            "kv_cache_dtype": encode(self.kv_cache_dtype),
            "kv_cache_memory_bytes": encode(self.kv_cache_memory_bytes),
            "kv_pool_storage": encode(self.kv_pool_storage),
            "kv_transfer_config": encode(self.kv_transfer_config),
            "lora": encode(self.lora),
            "multistream_dsv4_dsa_overlap": encode(self.multistream_dsv4_dsa_overlap),
            "num_gpu_blocks_override": encode(self.num_gpu_blocks_override),
            "offload": encode(self.offload),
            "offload_policy": encode(self.offload_policy),
            "operator_selection_summary": encode(self.operator_selection_summary),
            "pd_pool_summary": encode(self.pd_pool_summary),
            "rank_token_owners": encode(self.rank_token_owners),
            "recipe_binding_origins": encode(self.recipe_binding_origins),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "resource_fusion": encode(self.resource_fusion),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "sparse_kv_offload_base_page_groups": encode(self.sparse_kv_offload_base_page_groups),
            "sparse_kv_offload_budget": encode(self.sparse_kv_offload_budget),
            "startup_memory_profile": encode(self.startup_memory_profile),
            "vision_accounting": encode(self.vision_accounting),
        }


@dataclass(frozen=True, slots=True)
class MediaGridSpec:
    """Typed temporal/spatial patch grid for one multimodal media item."""

    frames: int = 1
    height_patches: int = 0
    width_patches: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "frames": encode(self.frames),
            "height_patches": encode(self.height_patches),
            "width_patches": encode(self.width_patches),
        }


@dataclass(frozen=True, slots=True)
class RequestMediaGridEntry:
    """Typed multimodal grid list keyed by request identifier."""

    request_id: str
    grids: tuple[MediaGridSpec, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "grids": encode(self.grids),
            "request_id": encode(self.request_id),
        }


@dataclass(frozen=True, slots=True)
class RequestMediaTokensEntry:
    """Typed multimodal media-token count keyed by request identifier."""

    request_id: str
    tokens: int = 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "request_id": encode(self.request_id),
            "tokens": encode(self.tokens),
        }


@dataclass(frozen=True, slots=True)
class RuntimeMediaEngramInput:
    """Typed per-request multimodal grids/tokens and Engram host offload parameters."""

    request_media_grids: tuple[RequestMediaGridEntry, ...] = ()
    request_media_tokens: tuple[RequestMediaTokensEntry, ...] = ()
    engram_host_hit_rate: Slot[float] = EMPTY_SLOT
    engram_prefetch_overlap: Slot[float] = EMPTY_SLOT

    def tokens_for(self, request_id: str) -> int:
        for entry in self.request_media_tokens:
            if entry.request_id == request_id:
                return entry.tokens
        return 0

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "engram_host_hit_rate": encode(self.engram_host_hit_rate),
            "engram_prefetch_overlap": encode(self.engram_prefetch_overlap),
            "request_media_grids": encode(self.request_media_grids),
            "request_media_tokens": encode(self.request_media_tokens),
        }
