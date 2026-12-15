# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Spine requested-option and single-spine contract receipt L0 records.

[Role] Define frozen L0 typed options and ``SingleSpineContractReceipt`` without
  legacy dict hydration or ``dict <-> Case`` round-trip logic.
[Invariants] Strictly typed frozen dataclasses with deterministic ``canonical_fields``.
[Timeouts & Locks] Pure metadata records; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot

from .checkpoint import CheckpointQuantMap
from .runtime_evidence import ScopedTpOverride


@dataclass(frozen=True, slots=True)
class PdKvTransferOptions:
    """Typed disaggregated KV-transfer options inside ``SpineRequestedOptions``."""

    protocol: str = ""
    transport_path: str = ""
    release_policy: str = ""
    mode: str = ""
    transport: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "mode": encode(self.mode),
            "protocol": encode(self.protocol),
            "release_policy": encode(self.release_policy),
            "transport": encode(self.transport),
            "transport_path": encode(self.transport_path),
        }


@dataclass(frozen=True, slots=True)
class SparseKvOffloadOptions:
    """Typed sparse KV offload configuration inside ``SpineRequestedOptions``."""

    as_boolean: bool = False
    enabled: Slot[bool] = EMPTY_SLOT
    dram_size_per_dp_gb: Slot[float] = EMPTY_SLOT
    topk_buffer_size: Slot[int] = EMPTY_SLOT
    miss_rate: Slot[float] = EMPTY_SLOT
    use_fused_copy_sfa: Slot[bool] = EMPTY_SLOT
    use_fused_overlap: Slot[bool] = EMPTY_SLOT
    keep_device_kv_cache: Slot[bool] = EMPTY_SLOT
    store_index_k_on_host: Slot[bool] = EMPTY_SLOT
    layerwise_kv_offload: Slot[bool] = EMPTY_SLOT
    num_shared_layers: Slot[int] = EMPTY_SLOT
    soc_family: Slot[str] = EMPTY_SLOT
    page_size: Slot[int] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "as_boolean": encode(self.as_boolean),
            "dram_size_per_dp_gb": encode(self.dram_size_per_dp_gb),
            "enabled": encode(self.enabled),
            "keep_device_kv_cache": encode(self.keep_device_kv_cache),
            "layerwise_kv_offload": encode(self.layerwise_kv_offload),
            "miss_rate": encode(self.miss_rate),
            "num_shared_layers": encode(self.num_shared_layers),
            "page_size": encode(self.page_size),
            "soc_family": encode(self.soc_family),
            "store_index_k_on_host": encode(self.store_index_k_on_host),
            "topk_buffer_size": encode(self.topk_buffer_size),
            "use_fused_copy_sfa": encode(self.use_fused_copy_sfa),
            "use_fused_overlap": encode(self.use_fused_overlap),
        }

    def to_wire_value(self) -> JsonValue:
        if self.as_boolean and self.enabled.present:
            return self.enabled.value
        out: JsonObject = {}
        if self.enabled.present:
            out["enabled"] = self.enabled.value
        if self.dram_size_per_dp_gb.present:
            out["dram_size_per_dp_gb"] = self.dram_size_per_dp_gb.value
        if self.topk_buffer_size.present:
            out["topk_buffer_size"] = self.topk_buffer_size.value
        if self.miss_rate.present:
            out["miss_rate"] = self.miss_rate.value
        if self.use_fused_copy_sfa.present:
            out["use_fused_copy_sfa"] = self.use_fused_copy_sfa.value
        if self.use_fused_overlap.present:
            out["use_fused_overlap"] = self.use_fused_overlap.value
        if self.keep_device_kv_cache.present:
            out["keep_device_kv_cache"] = self.keep_device_kv_cache.value
        if self.store_index_k_on_host.present:
            out["store_index_k_on_host"] = self.store_index_k_on_host.value
        if self.layerwise_kv_offload.present:
            out["layerwise_kv_offload"] = self.layerwise_kv_offload.value
        if self.num_shared_layers.present:
            out["num_shared_layers"] = self.num_shared_layers.value
        if self.soc_family.present:
            out["soc_family"] = self.soc_family.value
        if self.page_size.present:
            out["page_size"] = self.page_size.value
        return out


@dataclass(frozen=True, slots=True)
class AscendCompilationOptions:
    """Typed ``ascend_compilation_config`` sub-options inside ``AdditionalStackOptions``."""

    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    enable_static_kernel: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    use_gegraph: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "enable_static_kernel": encode(self.enable_static_kernel),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "use_gegraph": encode(self.use_gegraph),
        }


@dataclass(frozen=True, slots=True)
class StackExtraOptions:
    """Typed ``stack_extra_config`` options inside ``SpineRequestedOptions``."""

    ascend_compilation_config: Slot[AscendCompilationOptions] = EMPTY_SLOT
    enable_flashcomm1: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    weight_nz_mode: str = ""
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    kv_trace_enabled: Slot[bool] = EMPTY_SLOT
    combine_quant_mode: Slot[int] = EMPTY_SLOT
    enable_mc2_hierarchy_comm: Slot[bool] = EMPTY_SLOT
    mc2_comm_alg: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "ascend_compilation_config": encode(self.ascend_compilation_config),
            "combine_quant_mode": encode(self.combine_quant_mode),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "enable_mc2_hierarchy_comm": encode(self.enable_mc2_hierarchy_comm),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "kv_trace_enabled": encode(self.kv_trace_enabled),
            "mc2_comm_alg": encode(self.mc2_comm_alg),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "weight_nz_mode": encode(self.weight_nz_mode),
        }


@dataclass(frozen=True, slots=True)
class DiffusionRequestedOptions:
    """Typed diffusion stack options inside ``SpineRequestedOptions``."""

    denoise_timesteps: Slot[int] = EMPTY_SLOT
    effective_denoise_timesteps: Slot[int] = EMPTY_SLOT
    latent_patches: Slot[int] = EMPTY_SLOT
    cfg_branches: Slot[int] = EMPTY_SLOT
    include_text_encode: Slot[bool] = EMPTY_SLOT
    include_vae_decode: Slot[bool] = EMPTY_SLOT
    text_encode_tokens: Slot[int] = EMPTY_SLOT
    sparse_attention_op: str = ""
    sparse_attention_keep_blocks: Slot[int] = EMPTY_SLOT
    sparsity_ratio: Slot[float] = EMPTY_SLOT
    block_size: Slot[int] = EMPTY_SLOT
    laurel_low_rank: Slot[int] = EMPTY_SLOT
    step_cache_warmup: Slot[int] = EMPTY_SLOT
    step_cache_interval: Slot[int] = EMPTY_SLOT
    step_cache_hit_ratio: Slot[float] = EMPTY_SLOT
    custom_ops: tuple[str, ...] = ()
    kv_dtype: str = ""
    wan22_weight_switch_step: Slot[int] = EMPTY_SLOT
    high_noise_weight_prefix: str = ""
    low_noise_weight_prefix: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "block_size": encode(self.block_size),
            "cfg_branches": encode(self.cfg_branches),
            "custom_ops": encode(self.custom_ops),
            "denoise_timesteps": encode(self.denoise_timesteps),
            "effective_denoise_timesteps": encode(self.effective_denoise_timesteps),
            "high_noise_weight_prefix": encode(self.high_noise_weight_prefix),
            "include_text_encode": encode(self.include_text_encode),
            "include_vae_decode": encode(self.include_vae_decode),
            "kv_dtype": encode(self.kv_dtype),
            "latent_patches": encode(self.latent_patches),
            "laurel_low_rank": encode(self.laurel_low_rank),
            "low_noise_weight_prefix": encode(self.low_noise_weight_prefix),
            "sparse_attention_keep_blocks": encode(self.sparse_attention_keep_blocks),
            "sparse_attention_op": encode(self.sparse_attention_op),
            "sparsity_ratio": encode(self.sparsity_ratio),
            "step_cache_hit_ratio": encode(self.step_cache_hit_ratio),
            "step_cache_interval": encode(self.step_cache_interval),
            "step_cache_warmup": encode(self.step_cache_warmup),
            "text_encode_tokens": encode(self.text_encode_tokens),
            "wan22_weight_switch_step": encode(self.wan22_weight_switch_step),
        }


@dataclass(frozen=True, slots=True)
class ConfigPackageEvidenceEntry:
    """One typed provider package presence observation."""

    package_name: str
    present: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "package_name": encode(self.package_name),
            "present": encode(self.present),
        }


@dataclass(frozen=True, slots=True)
class KvTransferConfigOption:
    """Typed KV connector configuration inside ``SpineRequestedOptions``."""

    kv_connector: str = ""
    kv_role: str = ""
    is_kv_consumer: Slot[bool] = EMPTY_SLOT
    is_kv_producer: Slot[bool] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "is_kv_consumer": encode(self.is_kv_consumer),
            "is_kv_producer": encode(self.is_kv_producer),
            "kv_connector": encode(self.kv_connector),
            "kv_role": encode(self.kv_role),
        }


@dataclass(frozen=True, slots=True)
class SpineFieldOriginEntry:
    """One option provenance record (option field name -> origin label)."""

    field_name: str
    origin: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "field_name": encode(self.field_name),
            "origin": encode(self.origin),
        }


@dataclass(frozen=True, slots=True)
class SpineRequestedOptions:
    """Closed strongly-typed options carried by ``SingleSpineContractReceipt``."""

    stack_version: str = ""
    stack_revision: str = ""
    installed_providers: Slot[tuple[str, ...]] = EMPTY_SLOT
    installed_providers_declared: Slot[bool] = EMPTY_SLOT
    config_package_evidence: tuple[ConfigPackageEvidenceEntry, ...] = ()
    optimization_mode: str = ""
    phase: str = ""
    target_quant_projection: str = ""
    optimizations: tuple[str, ...] = ()
    exclude_optimizations: tuple[str, ...] = ()
    max_num_seqs: Slot[int] = EMPTY_SLOT
    max_num_batched_tokens: Slot[int] = EMPTY_SLOT
    kv_block_size: Slot[int] = EMPTY_SLOT
    prompt_tokens: Slot[int] = EMPTY_SLOT
    pp_layer_partition: Slot[tuple[int, ...]] = EMPTY_SLOT
    draft_max_model_len: Slot[int] = EMPTY_SLOT
    sp: Slot[bool] = EMPTY_SLOT
    dcp_q_replicate: Slot[bool] = EMPTY_SLOT
    enable_pcp_o_proj_weight_sharding: Slot[bool] = EMPTY_SLOT
    enable_sfa_dcp_sharded_indexer: Slot[bool] = EMPTY_SLOT
    scoped_tp_config: Slot[ScopedTpOverride] = EMPTY_SLOT
    num_speculative_tokens: Slot[int] = EMPTY_SLOT
    speculative_k: Slot[int] = EMPTY_SLOT
    spec_method: str = ""
    mtp_acceptance_length: Slot[float] = EMPTY_SLOT
    kv_cache_dtype: str = ""
    kv_cache_dtype_explicit: Slot[bool] = EMPTY_SLOT
    indexer_kv_dtype: str = ""
    indexer_kv_dtype_explicit: Slot[bool] = EMPTY_SLOT
    mamba_cache_mode: str = ""
    kv_transfer_config: Slot[KvTransferConfigOption] = EMPTY_SLOT
    cudagraph_mode: str = ""
    cudagraph_capture_sizes: Slot[tuple[int, ...]] = EMPTY_SLOT
    graph_capture_mode: str = ""
    enforce_eager: Slot[bool] = EMPTY_SLOT
    enable_torch_compile: Slot[bool] = EMPTY_SLOT
    enable_npugraph_ex: Slot[bool] = EMPTY_SLOT
    enable_chunked_prefill: Slot[bool] = EMPTY_SLOT
    chunked_prefill: Slot[bool] = EMPTY_SLOT
    async_scheduling: Slot[bool] = EMPTY_SLOT
    draft_enforce_eager: Slot[bool] = EMPTY_SLOT
    enforce_eager_draft: Slot[bool] = EMPTY_SLOT
    use_replayssm: Slot[bool] = EMPTY_SLOT
    recover_ssm: Slot[bool] = EMPTY_SLOT
    enable_prefix_caching: Slot[bool] = EMPTY_SLOT
    enable_flashcomm1: Slot[bool] = EMPTY_SLOT
    enable_prefill_mc2: Slot[bool] = EMPTY_SLOT
    enable_shared_expert_dp: Slot[bool] = EMPTY_SLOT
    enable_force_eplb: Slot[bool] = EMPTY_SLOT
    force_eplb_transport: str = ""
    enable_mlapo: Slot[bool] = EMPTY_SLOT
    mix_placement: Slot[bool] = EMPTY_SLOT
    moe_comm_mode: str = ""
    enable_fused_mc2: Slot[int] = EMPTY_SLOT
    multistream_overlap_shared_expert: Slot[bool] = EMPTY_SLOT
    engram_cpu_offload: Slot[bool] = EMPTY_SLOT
    enable_super_kernel: Slot[bool] = EMPTY_SLOT
    enable_weight_nz_layout: Slot[bool] = EMPTY_SLOT
    include_proposed_pr: Slot[bool] = EMPTY_SLOT
    is_strided_kv_cache: Slot[bool] = EMPTY_SLOT
    grouped_gemm_bf16_nd: Slot[bool] = EMPTY_SLOT
    index_kernel_block_size: Slot[int] = EMPTY_SLOT
    hccl_op_expansion_mode: str = ""
    pd_kv_transfer: Slot[PdKvTransferOptions] = EMPTY_SLOT
    pd_kv_transfer_mode: str = ""
    pd_kv_transport: str = ""
    sparse_kv_offload: Slot[SparseKvOffloadOptions] = EMPTY_SLOT
    diffusion_options: Slot[DiffusionRequestedOptions] = EMPTY_SLOT
    stack_extra_config: Slot[StackExtraOptions] = EMPTY_SLOT
    unmapped_legacy_notes: OpaqueProvenance = EMPTY_PROVENANCE

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "async_scheduling": encode(self.async_scheduling),
            "chunked_prefill": encode(self.chunked_prefill),
            "config_package_evidence": encode(self.config_package_evidence),
            "cudagraph_capture_sizes": encode(self.cudagraph_capture_sizes),
            "cudagraph_mode": encode(self.cudagraph_mode),
            "dcp_q_replicate": encode(self.dcp_q_replicate),
            "diffusion_options": encode(self.diffusion_options),
            "draft_enforce_eager": encode(self.draft_enforce_eager),
            "draft_max_model_len": encode(self.draft_max_model_len),
            "enable_chunked_prefill": encode(self.enable_chunked_prefill),
            "enable_flashcomm1": encode(self.enable_flashcomm1),
            "enable_force_eplb": encode(self.enable_force_eplb),
            "enable_fused_mc2": encode(self.enable_fused_mc2),
            "enable_mlapo": encode(self.enable_mlapo),
            "enable_npugraph_ex": encode(self.enable_npugraph_ex),
            "enable_pcp_o_proj_weight_sharding": encode(self.enable_pcp_o_proj_weight_sharding),
            "enable_prefill_mc2": encode(self.enable_prefill_mc2),
            "enable_prefix_caching": encode(self.enable_prefix_caching),
            "enable_sfa_dcp_sharded_indexer": encode(self.enable_sfa_dcp_sharded_indexer),
            "enable_shared_expert_dp": encode(self.enable_shared_expert_dp),
            "enable_super_kernel": encode(self.enable_super_kernel),
            "enable_torch_compile": encode(self.enable_torch_compile),
            "enable_weight_nz_layout": encode(self.enable_weight_nz_layout),
            "enforce_eager": encode(self.enforce_eager),
            "enforce_eager_draft": encode(self.enforce_eager_draft),
            "engram_cpu_offload": encode(self.engram_cpu_offload),
            "exclude_optimizations": encode(self.exclude_optimizations),
            "force_eplb_transport": encode(self.force_eplb_transport),
            "graph_capture_mode": encode(self.graph_capture_mode),
            "grouped_gemm_bf16_nd": encode(self.grouped_gemm_bf16_nd),
            "hccl_op_expansion_mode": encode(self.hccl_op_expansion_mode),
            "include_proposed_pr": encode(self.include_proposed_pr),
            "index_kernel_block_size": encode(self.index_kernel_block_size),
            "indexer_kv_dtype": encode(self.indexer_kv_dtype),
            "indexer_kv_dtype_explicit": encode(self.indexer_kv_dtype_explicit),
            "installed_providers": encode(self.installed_providers),
            "installed_providers_declared": encode(self.installed_providers_declared),
            "is_strided_kv_cache": encode(self.is_strided_kv_cache),
            "kv_block_size": encode(self.kv_block_size),
            "kv_cache_dtype": encode(self.kv_cache_dtype),
            "kv_cache_dtype_explicit": encode(self.kv_cache_dtype_explicit),
            "kv_transfer_config": encode(self.kv_transfer_config),
            "mamba_cache_mode": encode(self.mamba_cache_mode),
            "max_num_batched_tokens": encode(self.max_num_batched_tokens),
            "max_num_seqs": encode(self.max_num_seqs),
            "mix_placement": encode(self.mix_placement),
            "moe_comm_mode": encode(self.moe_comm_mode),
            "mtp_acceptance_length": encode(self.mtp_acceptance_length),
            "multistream_overlap_shared_expert": encode(self.multistream_overlap_shared_expert),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
            "optimization_mode": encode(self.optimization_mode),
            "optimizations": encode(self.optimizations),
            "pd_kv_transfer": encode(self.pd_kv_transfer),
            "pd_kv_transfer_mode": encode(self.pd_kv_transfer_mode),
            "pd_kv_transport": encode(self.pd_kv_transport),
            "phase": encode(self.phase),
            "pp_layer_partition": encode(self.pp_layer_partition),
            "prompt_tokens": encode(self.prompt_tokens),
            "recover_ssm": encode(self.recover_ssm),
            "scoped_tp_config": encode(self.scoped_tp_config),
            "sp": encode(self.sp),
            "sparse_kv_offload": encode(self.sparse_kv_offload),
            "spec_method": encode(self.spec_method),
            "speculative_k": encode(self.speculative_k),
            "stack_extra_config": encode(self.stack_extra_config),
            "stack_revision": encode(self.stack_revision),
            "stack_version": encode(self.stack_version),
            "target_quant_projection": encode(self.target_quant_projection),
            "unmapped_legacy_notes": encode(self.unmapped_legacy_notes),
            "use_replayssm": encode(self.use_replayssm),
        }


@dataclass(frozen=True, slots=True)
class SingleSpineContractReceipt:
    """Typed single-spine composition summary and stateless contract rehydration inputs."""

    stack_id: str = ""
    stack_track: str = ""
    workload_domain: str = ""
    work_unit_kind: str = ""
    deployment_mode: str = ""
    deployment_mode_origin: str = ""
    checkpoint_id: str = ""
    checkpoint_digest: str = ""
    checkpoint_format: str = ""
    checkpoint_origin: str = ""
    quant_plan_digest: str = ""
    quant_provenance: str = ""
    kv_cache_abi_count: int = 0
    index_cache_abi_count: int = 0
    recurrent_state_abi_count: int = 0
    prepared_weights: tuple[str, ...] = ()
    packed_groups_count: int = 0
    lowering_plan_digest: str = ""
    allowed_rewrite_tracks: tuple[str, ...] = ()
    recipe_bindings_count: int = 0
    scenario_contract_digest: str = ""
    has_contract_inputs: bool = False
    checkpoint: Slot[CheckpointQuantMap] = EMPTY_SLOT
    checkpoint_ref: str = ""
    eff_role: str = ""
    eff_phase: str = ""
    norm_role: str = ""
    canonical_track: str = ""
    prompt_tokens: Slot[int] = EMPTY_SLOT
    concurrency: Slot[int] = EMPTY_SLOT
    mtp_tokens: int = 0
    require_scenario: bool = False
    speculative_policy_method: str = ""
    speculative_policy_tokens: int = 0
    requested_options: SpineRequestedOptions = field(default_factory=SpineRequestedOptions)
    field_origins: tuple[SpineFieldOriginEntry, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allowed_rewrite_tracks": encode(self.allowed_rewrite_tracks),
            "canonical_track": encode(self.canonical_track),
            "checkpoint": encode(self.checkpoint),
            "checkpoint_digest": encode(self.checkpoint_digest),
            "checkpoint_format": encode(self.checkpoint_format),
            "checkpoint_id": encode(self.checkpoint_id),
            "checkpoint_origin": encode(self.checkpoint_origin),
            "checkpoint_ref": encode(self.checkpoint_ref),
            "concurrency": encode(self.concurrency),
            "deployment_mode": encode(self.deployment_mode),
            "deployment_mode_origin": encode(self.deployment_mode_origin),
            "eff_phase": encode(self.eff_phase),
            "eff_role": encode(self.eff_role),
            "field_origins": encode(self.field_origins),
            "has_contract_inputs": encode(self.has_contract_inputs),
            "index_cache_abi_count": encode(self.index_cache_abi_count),
            "kv_cache_abi_count": encode(self.kv_cache_abi_count),
            "lowering_plan_digest": encode(self.lowering_plan_digest),
            "mtp_tokens": encode(self.mtp_tokens),
            "norm_role": encode(self.norm_role),
            "packed_groups_count": encode(self.packed_groups_count),
            "prepared_weights": encode(self.prepared_weights),
            "prompt_tokens": encode(self.prompt_tokens),
            "quant_plan_digest": encode(self.quant_plan_digest),
            "quant_provenance": encode(self.quant_provenance),
            "recipe_bindings_count": encode(self.recipe_bindings_count),
            "recurrent_state_abi_count": encode(self.recurrent_state_abi_count),
            "requested_options": encode(self.requested_options),
            "require_scenario": encode(self.require_scenario),
            "scenario_contract_digest": encode(self.scenario_contract_digest),
            "speculative_policy_method": encode(self.speculative_policy_method),
            "speculative_policy_tokens": encode(self.speculative_policy_tokens),
            "stack_id": encode(self.stack_id),
            "stack_track": encode(self.stack_track),
            "work_unit_kind": encode(self.work_unit_kind),
            "workload_domain": encode(self.workload_domain),
        }
