# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L0 pure-intent ``SimulationSpec`` and its six orthogonal groups + expert zone.

[Role] Define ``HardwareTarget``, ``ParallelSpec``, ``RuntimeEnv``,
  ``OptimizationSpec``, ``SpeculationSpec``, ``WorkloadSpec``,
  ``ExpertOverrides``, and ``SimulationSpec`` with deterministic SHA-256
  ``spec_digest``, chainable ``.with_*`` modifiers, and production admission
  guards; re-export ``ProfilerEvidence`` and dynamic step request types.
[Invariants] Strictly L0; ``UNSET`` is distinct from ``False`` and ``0`` in
  both value semantics and ``spec_digest``. Non-shipping admission tiers or
  structural/counterfactual overrides cannot masquerade as ``certified_shipping``.
[Timeouts & Locks] Pure frozen validation and SHA-256 hashing; no I/O.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
from mindie_agent.sim.schema.json_wire import JsonTree, decode_json_object, encode_json
from mindie_agent.sim.schema.model_types import QuantSpec

from .diagnostics import admission_error, invalid_value_error
from .overrides import UNSET, Maybe, UnsetType, is_set
from .profiler_evidence import ProfilerEvidence as ProfilerEvidence
from .profiler_evidence import ProfilerSequenceEvidence as ProfilerSequenceEvidence
from .profiler_evidence import ProfilerStepEvidence as ProfilerStepEvidence
from .requests import DecodeRequest as DecodeRequest
from .requests import DenoiseRequest as DenoiseRequest
from .requests import PrefillRequest as PrefillRequest
from .requests import RequestView as RequestView
from .requests import StepWorkloadRequest as StepWorkloadRequest
from .requests import VerifyRequest as VerifyRequest
from .validation import (
    ADMISSION_TIERS,
    COLLECTIVE_STARTUP_MODES,
    FEATURE_TRACKS,
    FUSED_MC2_LEVELS,
    GRAPH_CAPTURE_MODES,
    HCCL_EXPANSION_MODES,
    KEEP,
    MATRIX_COMPUTE_POLICIES,
    MOE_COMM_MODES,
    MOE_ROUTING_ASSUMPTIONS,
    TASK_QUEUE_LEVELS,
    UNSET_WIRE_MARKER,
    WORKLOAD_ROLES,
    AdmissionTier,
    CollectiveStartupMode,
    FeatureTrackKind,
    GraphCaptureMode,
    HcclExpansionMode,
    KeepType,
    MatrixComputePolicy,
    MoeCommModeKind,
    MoeRoutingAssumptionKind,
    ProfilerStepPhase,
    ProfilerStepScope,
    SpeculationMethod,
    SpeculationMethodAlias,
    TaskQueueLevelSpec,
    WorkloadRole,
    canonical_quant_token_for_spec,
    coerce_float_pairs,
    coerce_inline_model_config,
    coerce_int_pairs,
    coerce_quant_spec,
    coerce_str_pairs,
    normalize_speculation_method,
    pick_value,
    require_bool,
    require_float_pairs,
    require_int_member,
    require_member,
    require_nonempty_str,
    require_nonneg_int,
    require_pos_float,
    require_pos_int,
    require_pos_int_pairs,
    require_pos_int_tuple,
    require_str_pairs,
    require_valid_quant_token,
    wire_int_tuple,
    wire_maybe,
    wire_pairs_float,
    wire_pairs_int,
    wire_pairs_str,
    wire_str_set,
)


@dataclass(frozen=True, slots=True)
class InlineModelConfig:
    """Immutable strongly-typed inline HuggingFace ``config.json`` payload."""

    name: str
    config_json: str

    def __post_init__(self) -> None:
        require_nonempty_str(self.name, "model_config.name")
        require_nonempty_str(self.config_json, "model_config.config_json")
        try:
            decoded = decode_json_object(self.config_json)
        except ValueError as exc:
            raise invalid_value_error(
                "model_config.config_json",
                self.config_json,
                reason=f"Invalid inline model_config JSON: {exc}",
                suggested_fix="Construct InlineModelConfig via InlineModelConfig.from_mapping(...).",
            ) from exc
        if not decoded:
            raise invalid_value_error(
                "model_config.config_json",
                self.config_json,
                reason="Inline model_config JSON object cannot be empty.",
                suggested_fix="Provide a non-empty HuggingFace config.json mapping.",
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonTree], *, path: str = "model") -> InlineModelConfig:
        name, norm = coerce_inline_model_config(raw, path)
        return cls(name=name, config_json=encode_json(norm, compact=True, ensure_ascii=True))

    def to_dict(self) -> JsonObject:
        return decode_json_object(self.config_json)


@dataclass(frozen=True, slots=True)
class HardwareTarget:
    """Group 1: target Ascend SKU, cluster size, and topology selection."""

    sku: str
    num_devices: int = 1
    ranks_per_node: Maybe[int] = UNSET
    topology_preset: Maybe[str] = UNSET
    superpod_size: Maybe[int] = UNSET

    def __post_init__(self) -> None:
        require_nonempty_str(self.sku, "hardware.sku")
        require_pos_int(self.num_devices, "hardware.num_devices")
        require_pos_int(self.ranks_per_node, "hardware.ranks_per_node")
        require_nonempty_str(self.topology_preset, "hardware.topology_preset")
        require_pos_int(self.superpod_size, "hardware.superpod_size")

    def canonical_wire(self) -> JsonObject:
        return {
            "num_devices": self.num_devices,
            "ranks_per_node": wire_maybe(self.ranks_per_node),
            "sku": self.sku,
            "superpod_size": wire_maybe(self.superpod_size),
            "topology_preset": wire_maybe(self.topology_preset),
        }


@dataclass(frozen=True, slots=True)
class ParallelSpec:
    """Group 2: declarative parallel decomposition with single canonical ``scoped_tp``."""

    tp: Maybe[int] = UNSET
    dp: Maybe[int] = UNSET
    ep: Maybe[int] = UNSET
    pp: Maybe[int] = UNSET
    pcp: Maybe[int] = UNSET
    dcp: Maybe[int] = UNSET
    sp: Maybe[bool] = UNSET
    pp_layer_partition: Maybe[tuple[int, ...]] = UNSET
    scoped_tp: Maybe[tuple[tuple[str, int], ...]] = UNSET
    shared_expert_dp: Maybe[bool] = UNSET
    redundant_experts_per_rank: Maybe[int] = UNSET
    linear_sharding: Maybe[tuple[tuple[str, int], ...]] = UNSET
    pcp_o_proj_weight_sharding: Maybe[bool] = UNSET
    dcp_q_replicate: Maybe[bool] = UNSET

    def __post_init__(self) -> None:
        require_pos_int(self.tp, "parallel.tp")
        require_pos_int(self.dp, "parallel.dp")
        require_pos_int(self.ep, "parallel.ep")
        require_pos_int(self.pp, "parallel.pp")
        require_pos_int(self.pcp, "parallel.pcp")
        require_pos_int(self.dcp, "parallel.dcp")
        require_bool(self.sp, "parallel.sp")
        if is_set(self.pp_layer_partition) and (
            not self.pp_layer_partition
            or any(type(n) is not int or n < 1 for n in self.pp_layer_partition)
        ):
            raise invalid_value_error(
                "parallel.pp_layer_partition",
                self.pp_layer_partition,
                reason="pp_layer_partition must be a non-empty tuple of positive integers.",
                suggested_fix="Provide positive layer counts per PP stage, e.g. (32, 32).",
            )
        require_pos_int_pairs(self.scoped_tp, "parallel.scoped_tp")
        require_bool(self.shared_expert_dp, "parallel.shared_expert_dp")
        require_nonneg_int(self.redundant_experts_per_rank, "parallel.redundant_experts_per_rank")
        require_pos_int_pairs(self.linear_sharding, "parallel.linear_sharding")
        require_bool(self.pcp_o_proj_weight_sharding, "parallel.pcp_o_proj_weight_sharding")
        require_bool(self.dcp_q_replicate, "parallel.dcp_q_replicate")

    def canonical_wire(self) -> JsonObject:
        return {
            "dcp": wire_maybe(self.dcp),
            "dcp_q_replicate": wire_maybe(self.dcp_q_replicate),
            "dp": wire_maybe(self.dp),
            "ep": wire_maybe(self.ep),
            "linear_sharding": wire_pairs_int(self.linear_sharding),
            "pcp": wire_maybe(self.pcp),
            "pcp_o_proj_weight_sharding": wire_maybe(self.pcp_o_proj_weight_sharding),
            "pp": wire_maybe(self.pp),
            "pp_layer_partition": wire_int_tuple(self.pp_layer_partition),
            "redundant_experts_per_rank": wire_maybe(self.redundant_experts_per_rank),
            "scoped_tp": wire_pairs_int(self.scoped_tp),
            "shared_expert_dp": wire_maybe(self.shared_expert_dp),
            "sp": wire_maybe(self.sp),
            "tp": wire_maybe(self.tp),
        }


@dataclass(frozen=True, slots=True)
class RuntimeEnv:
    """Group 3: software stack pin, CANN runtime, HCCL mode, and provider declarations."""

    stack: Maybe[str] = UNSET
    stack_pin: Maybe[str] = UNSET
    cann_version: Maybe[str] = UNSET
    hccl_op_expansion_mode: Maybe[HcclExpansionMode] = UNSET
    hccl_algorithms: Maybe[tuple[tuple[str, str], ...]] = UNSET
    hccl_buffsize_mib: Maybe[int] = UNSET
    hccl_buffsize_ep_mib: Maybe[int] = UNSET
    hccl_intra_roce_enable: Maybe[bool] = UNSET
    hccl_intra_pcie_enable: Maybe[bool] = UNSET
    task_queue_level: Maybe[TaskQueueLevelSpec] = UNSET
    allocator_settings: Maybe[tuple[tuple[str, str], ...]] = UNSET
    installed_providers: Maybe[frozenset[str]] = UNSET
    provider_evidence: Maybe[tuple[tuple[str, str], ...]] = UNSET

    def __post_init__(self) -> None:
        require_nonempty_str(self.stack, "env.stack")
        require_nonempty_str(self.stack_pin, "env.stack_pin")
        require_nonempty_str(self.cann_version, "env.cann_version")
        require_member(self.hccl_op_expansion_mode, HCCL_EXPANSION_MODES, "env.hccl_op_expansion_mode")
        require_str_pairs(self.hccl_algorithms, "env.hccl_algorithms")
        require_nonneg_int(self.hccl_buffsize_mib, "env.hccl_buffsize_mib")
        require_nonneg_int(self.hccl_buffsize_ep_mib, "env.hccl_buffsize_ep_mib")
        require_bool(self.hccl_intra_roce_enable, "env.hccl_intra_roce_enable")
        require_bool(self.hccl_intra_pcie_enable, "env.hccl_intra_pcie_enable")
        require_int_member(self.task_queue_level, TASK_QUEUE_LEVELS, "env.task_queue_level")
        require_str_pairs(self.allocator_settings, "env.allocator_settings")
        require_str_pairs(self.provider_evidence, "env.provider_evidence")

    def canonical_wire(self) -> JsonObject:
        return {
            "allocator_settings": wire_pairs_str(self.allocator_settings),
            "cann_version": wire_maybe(self.cann_version),
            "hccl_algorithms": wire_pairs_str(self.hccl_algorithms),
            "hccl_buffsize_ep_mib": wire_maybe(self.hccl_buffsize_ep_mib),
            "hccl_buffsize_mib": wire_maybe(self.hccl_buffsize_mib),
            "hccl_intra_pcie_enable": wire_maybe(self.hccl_intra_pcie_enable),
            "hccl_intra_roce_enable": wire_maybe(self.hccl_intra_roce_enable),
            "hccl_op_expansion_mode": wire_maybe(self.hccl_op_expansion_mode),
            "installed_providers": wire_str_set(self.installed_providers),
            "provider_evidence": wire_pairs_str(self.provider_evidence),
            "stack": wire_maybe(self.stack),
            "stack_pin": wire_maybe(self.stack_pin),
            "task_queue_level": wire_maybe(self.task_queue_level),
        }


@dataclass(frozen=True, slots=True)
class OptimizationSpec:
    """Group 4: quantization, graph capture, MoE communication, and overlap switches."""

    quant: Maybe[str] = UNSET
    quant_spec: Maybe[QuantSpec] = UNSET
    kv_cache_dtype: Maybe[str] = UNSET
    indexer_kv_dtype: Maybe[str] = UNSET
    graph_capture: Maybe[GraphCaptureMode] = UNSET
    cudagraph_capture_sizes: Maybe[tuple[int, ...]] = UNSET
    torch_compile: Maybe[bool] = UNSET
    npugraph_ex: Maybe[bool] = UNSET
    enable_super_kernel: Maybe[bool] = UNSET
    flashcomm1: Maybe[bool] = UNSET
    fused_mc2: Maybe[int] = UNSET
    prefill_mc2: Maybe[bool] = UNSET
    force_eplb: Maybe[bool] = UNSET
    mlapo: Maybe[bool] = UNSET
    multistream_shared_expert: Maybe[bool] = UNSET
    mix_placement: Maybe[bool] = UNSET
    sfa_dcp_sharded_indexer: Maybe[bool] = UNSET
    moe_comm_mode: Maybe[MoeCommModeKind] = UNSET
    engram_cpu_offload: Maybe[bool] = UNSET
    sparse_kv_offload: Maybe[bool] = UNSET
    feature_track: Maybe[FeatureTrackKind] = UNSET

    def __post_init__(self) -> None:
        require_nonempty_str(self.quant, "opt.quant")
        require_valid_quant_token(self.quant, "opt.quant")
        require_nonempty_str(self.kv_cache_dtype, "opt.kv_cache_dtype")
        require_nonempty_str(self.indexer_kv_dtype, "opt.indexer_kv_dtype")
        require_member(self.graph_capture, GRAPH_CAPTURE_MODES, "opt.graph_capture")
        require_pos_int_tuple(self.cudagraph_capture_sizes, "opt.cudagraph_capture_sizes", allow_empty=True)
        require_bool(self.torch_compile, "opt.torch_compile")
        require_bool(self.npugraph_ex, "opt.npugraph_ex")
        require_bool(self.enable_super_kernel, "opt.enable_super_kernel")
        require_bool(self.flashcomm1, "opt.flashcomm1")
        require_int_member(self.fused_mc2, FUSED_MC2_LEVELS, "opt.fused_mc2")
        require_bool(self.prefill_mc2, "opt.prefill_mc2")
        require_bool(self.force_eplb, "opt.force_eplb")
        require_bool(self.mlapo, "opt.mlapo")
        require_bool(self.multistream_shared_expert, "opt.multistream_shared_expert")
        require_bool(self.mix_placement, "opt.mix_placement")
        require_bool(self.sfa_dcp_sharded_indexer, "opt.sfa_dcp_sharded_indexer")
        require_member(self.moe_comm_mode, MOE_COMM_MODES, "opt.moe_comm_mode")
        require_bool(self.engram_cpu_offload, "opt.engram_cpu_offload")
        require_bool(self.sparse_kv_offload, "opt.sparse_kv_offload")
        require_member(self.feature_track, FEATURE_TRACKS, "opt.feature_track")

    def canonical_wire(self) -> JsonObject:
        qspec_wire: JsonValue = {UNSET_WIRE_MARKER: True} if self.quant_spec is UNSET else self.quant_spec.to_dict()
        return {
            "cudagraph_capture_sizes": wire_int_tuple(self.cudagraph_capture_sizes),
            "enable_super_kernel": wire_maybe(self.enable_super_kernel),
            "engram_cpu_offload": wire_maybe(self.engram_cpu_offload),
            "feature_track": wire_maybe(self.feature_track),
            "flashcomm1": wire_maybe(self.flashcomm1),
            "force_eplb": wire_maybe(self.force_eplb),
            "fused_mc2": wire_maybe(self.fused_mc2),
            "graph_capture": wire_maybe(self.graph_capture),
            "indexer_kv_dtype": wire_maybe(self.indexer_kv_dtype),
            "kv_cache_dtype": wire_maybe(self.kv_cache_dtype),
            "mix_placement": wire_maybe(self.mix_placement),
            "mlapo": wire_maybe(self.mlapo),
            "moe_comm_mode": wire_maybe(self.moe_comm_mode),
            "multistream_shared_expert": wire_maybe(self.multistream_shared_expert),
            "npugraph_ex": wire_maybe(self.npugraph_ex),
            "prefill_mc2": wire_maybe(self.prefill_mc2),
            "quant": wire_maybe(self.quant),
            "quant_spec": qspec_wire,
            "sfa_dcp_sharded_indexer": wire_maybe(self.sfa_dcp_sharded_indexer),
            "sparse_kv_offload": wire_maybe(self.sparse_kv_offload),
            "torch_compile": wire_maybe(self.torch_compile),
        }


@dataclass(frozen=True, slots=True)
class _SpeculationSpecBase:
    method: Maybe[SpeculationMethod] = UNSET
    draft_model: Maybe[str] = UNSET
    proposal_tokens: Maybe[int] = UNSET
    acceptance_length: Maybe[float] = UNSET
    observed_acceptance_length: Maybe[float] = UNSET
    draft_max_model_len: Maybe[int] = UNSET
    draft_enforce_eager: Maybe[bool] = UNSET
    recover_ssm: Maybe[bool] = UNSET
    allow_synthetic_gqa_draft: Maybe[bool] = UNSET


@dataclass(frozen=True, slots=True, init=False)
class SpeculationSpec(_SpeculationSpecBase):
    """Group 5: speculative decoding method, draft configuration, and SSM rollback."""

    def __init__(
        self, method: Maybe[SpeculationMethod | str] = UNSET, draft_model: Maybe[str] = UNSET,
        proposal_tokens: Maybe[int] = UNSET, acceptance_length: Maybe[float] = UNSET,
        observed_acceptance_length: Maybe[float] = UNSET, draft_max_model_len: Maybe[int] = UNSET,
        draft_enforce_eager: Maybe[bool] = UNSET, recover_ssm: Maybe[bool] = UNSET,
        allow_synthetic_gqa_draft: Maybe[bool] = UNSET,
    ) -> None:
        norm_method: Maybe[SpeculationMethod] = normalize_speculation_method(method, "speculation.method")[0] if is_set(method) else UNSET
        super(SpeculationSpec, self).__init__(
            method=norm_method, draft_model=draft_model, proposal_tokens=proposal_tokens,
            acceptance_length=acceptance_length, observed_acceptance_length=observed_acceptance_length,
            draft_max_model_len=draft_max_model_len, draft_enforce_eager=draft_enforce_eager,
            recover_ssm=recover_ssm, allow_synthetic_gqa_draft=allow_synthetic_gqa_draft,
        )

    def __post_init__(self) -> None:
        require_nonempty_str(self.draft_model, "speculation.draft_model")
        require_nonneg_int(self.proposal_tokens, "speculation.proposal_tokens")
        require_pos_float(self.acceptance_length, "speculation.acceptance_length", minimum=1.0, strict_gt=False)
        require_pos_float(self.observed_acceptance_length, "speculation.observed_acceptance_length", minimum=1.0, strict_gt=False)
        require_pos_int(self.draft_max_model_len, "speculation.draft_max_model_len")
        require_bool(self.draft_enforce_eager, "speculation.draft_enforce_eager")
        require_bool(self.recover_ssm, "speculation.recover_ssm")
        require_bool(self.allow_synthetic_gqa_draft, "speculation.allow_synthetic_gqa_draft")

    def canonical_wire(self) -> JsonObject:
        return {
            "acceptance_length": wire_maybe(self.acceptance_length), "allow_synthetic_gqa_draft": wire_maybe(self.allow_synthetic_gqa_draft),
            "draft_enforce_eager": wire_maybe(self.draft_enforce_eager), "draft_max_model_len": wire_maybe(self.draft_max_model_len),
            "draft_model": wire_maybe(self.draft_model), "method": wire_maybe(self.method),
            "observed_acceptance_length": wire_maybe(self.observed_acceptance_length), "proposal_tokens": wire_maybe(self.proposal_tokens),
            "recover_ssm": wire_maybe(self.recover_ssm),
        }


@dataclass(frozen=True, slots=True)
class WorkloadSpec:
    """Group 6: serving traffic, scheduler limits, PD role, and canonical SLO bounds."""

    prompt_tokens: Maybe[int] = UNSET
    output_tokens: Maybe[int] = UNSET
    concurrency: Maybe[int] = UNSET
    prefix_tokens: Maybe[int] = UNSET
    arrival_gap_ms: Maybe[float] = UNSET
    block_size: Maybe[int] = UNSET
    max_model_len: Maybe[int] = UNSET
    max_num_seqs: Maybe[int] = UNSET
    max_num_batched_tokens: Maybe[int] = UNSET
    chunked_prefill: Maybe[bool] = UNSET
    async_scheduling: Maybe[bool] = UNSET
    role: Maybe[WorkloadRole] = UNSET
    ttft_slo_ms: Maybe[float] = UNSET
    tpot_slo_ms: Maybe[float] = UNSET
    pd_kv_transfer: Maybe[str] = UNSET
    prefix_cache: Maybe[bool] = UNSET
    recompute_scheduler_enable: Maybe[bool] = UNSET
    moe_routing_assumption: Maybe[MoeRoutingAssumptionKind] = UNSET
    moe_routing_phase: Maybe[int] = UNSET

    def __post_init__(self) -> None:
        require_pos_int(self.prompt_tokens, "workload.prompt_tokens")
        require_pos_int(self.output_tokens, "workload.output_tokens")
        require_pos_int(self.concurrency, "workload.concurrency")
        require_nonneg_int(self.prefix_tokens, "workload.prefix_tokens")
        require_pos_float(self.arrival_gap_ms, "workload.arrival_gap_ms", minimum=0.0, strict_gt=False)
        require_pos_int(self.block_size, "workload.block_size")
        require_pos_int(self.max_model_len, "workload.max_model_len")
        require_pos_int(self.max_num_seqs, "workload.max_num_seqs")
        require_pos_int(self.max_num_batched_tokens, "workload.max_num_batched_tokens")
        require_bool(self.chunked_prefill, "workload.chunked_prefill")
        require_bool(self.async_scheduling, "workload.async_scheduling")
        require_member(self.role, WORKLOAD_ROLES, "workload.role")
        require_pos_float(self.ttft_slo_ms, "workload.ttft_slo_ms", minimum=0.0, strict_gt=True)
        require_pos_float(self.tpot_slo_ms, "workload.tpot_slo_ms", minimum=0.0, strict_gt=True)
        require_nonempty_str(self.pd_kv_transfer, "workload.pd_kv_transfer")
        require_bool(self.prefix_cache, "workload.prefix_cache")
        require_bool(self.recompute_scheduler_enable, "workload.recompute_scheduler_enable")
        require_member(self.moe_routing_assumption, MOE_ROUTING_ASSUMPTIONS, "workload.moe_routing_assumption")
        require_nonneg_int(self.moe_routing_phase, "workload.moe_routing_phase")
        if is_set(self.prefix_tokens) and is_set(self.prompt_tokens) and self.prefix_tokens > self.prompt_tokens:
            raise invalid_value_error(
                "workload.prefix_tokens",
                self.prefix_tokens,
                reason=f"prefix_tokens ({self.prefix_tokens}) exceeds prompt_tokens ({self.prompt_tokens}).",
                suggested_fix="Set workload.prefix_tokens <= workload.prompt_tokens.",
            )

    def canonical_wire(self) -> JsonObject:
        return {
            "arrival_gap_ms": wire_maybe(self.arrival_gap_ms),
            "async_scheduling": wire_maybe(self.async_scheduling),
            "block_size": wire_maybe(self.block_size),
            "chunked_prefill": wire_maybe(self.chunked_prefill),
            "concurrency": wire_maybe(self.concurrency),
            "max_model_len": wire_maybe(self.max_model_len),
            "max_num_batched_tokens": wire_maybe(self.max_num_batched_tokens),
            "max_num_seqs": wire_maybe(self.max_num_seqs),
            "moe_routing_assumption": wire_maybe(self.moe_routing_assumption),
            "moe_routing_phase": wire_maybe(self.moe_routing_phase),
            "output_tokens": wire_maybe(self.output_tokens),
            "pd_kv_transfer": wire_maybe(self.pd_kv_transfer),
            "prefix_cache": wire_maybe(self.prefix_cache),
            "prefix_tokens": wire_maybe(self.prefix_tokens),
            "prompt_tokens": wire_maybe(self.prompt_tokens),
            "recompute_scheduler_enable": wire_maybe(self.recompute_scheduler_enable),
            "role": wire_maybe(self.role),
            "tpot_slo_ms": wire_maybe(self.tpot_slo_ms),
            "ttft_slo_ms": wire_maybe(self.ttft_slo_ms),
        }


@dataclass(frozen=True, slots=True)
class ExpertOverrides:
    """Isolated expert overrides quarantined from certified shipping defaults."""

    layers: Maybe[int] = UNSET
    n_routed_experts: Maybe[int] = UNSET
    num_experts_per_tok: Maybe[int] = UNSET
    promote_dense_to_moe: Maybe[bool] = UNSET
    language_model_only: Maybe[bool] = UNSET
    collective_startup_mode: Maybe[CollectiveStartupMode] = UNSET
    matrix_compute_policy: Maybe[MatrixComputePolicy] = UNSET
    hardware_derivation: Maybe[tuple[tuple[str, str], ...]] = UNSET
    fabric_overrides: Maybe[tuple[tuple[str, float], ...]] = UNSET
    diffusion_options: Maybe[tuple[tuple[str, str], ...]] = UNSET

    def __post_init__(self) -> None:
        require_pos_int(self.layers, "expert.layers")
        require_pos_int(self.n_routed_experts, "expert.n_routed_experts")
        require_pos_int(self.num_experts_per_tok, "expert.num_experts_per_tok")
        if (
            is_set(self.n_routed_experts)
            and is_set(self.num_experts_per_tok)
            and self.num_experts_per_tok > self.n_routed_experts
        ):
            raise invalid_value_error(
                "expert.num_experts_per_tok",
                self.num_experts_per_tok,
                reason="num_experts_per_tok cannot exceed n_routed_experts.",
                suggested_fix="Ensure expert.num_experts_per_tok <= expert.n_routed_experts.",
            )
        require_bool(self.promote_dense_to_moe, "expert.promote_dense_to_moe")
        require_bool(self.language_model_only, "expert.language_model_only")
        require_member(self.collective_startup_mode, COLLECTIVE_STARTUP_MODES, "expert.collective_startup_mode")
        require_member(self.matrix_compute_policy, MATRIX_COMPUTE_POLICIES, "expert.matrix_compute_policy")
        require_str_pairs(self.hardware_derivation, "expert.hardware_derivation")
        require_float_pairs(self.fabric_overrides, "expert.fabric_overrides")
        require_str_pairs(self.diffusion_options, "expert.diffusion_options")

    @property
    def has_structural_mutation(self) -> bool:
        """Return True when expert knobs mutate model/hardware structure away from shipping truth."""
        return (
            is_set(self.layers)
            or is_set(self.n_routed_experts)
            or is_set(self.num_experts_per_tok)
            or self.promote_dense_to_moe is True
            or is_set(self.hardware_derivation)
            or is_set(self.fabric_overrides)
        )

    def canonical_wire(self) -> JsonObject:
        return {
            "collective_startup_mode": wire_maybe(self.collective_startup_mode),
            "diffusion_options": wire_pairs_str(self.diffusion_options),
            "fabric_overrides": wire_pairs_float(self.fabric_overrides),
            "hardware_derivation": wire_pairs_str(self.hardware_derivation),
            "language_model_only": wire_maybe(self.language_model_only),
            "layers": wire_maybe(self.layers),
            "matrix_compute_policy": wire_maybe(self.matrix_compute_policy),
            "n_routed_experts": wire_maybe(self.n_routed_experts),
            "num_experts_per_tok": wire_maybe(self.num_experts_per_tok),
            "promote_dense_to_moe": wire_maybe(self.promote_dense_to_moe),
        }


@dataclass(frozen=True, slots=True)
class SimulationSpec:
    """Canonical L0 user intent contract combining 6 orthogonal groups + expert zone."""

    model: str
    hardware: HardwareTarget
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    env: RuntimeEnv = field(default_factory=RuntimeEnv)
    opt: OptimizationSpec = field(default_factory=OptimizationSpec)
    speculation: SpeculationSpec = field(default_factory=SpeculationSpec)
    workload: WorkloadSpec = field(default_factory=WorkloadSpec)
    expert: ExpertOverrides = field(default_factory=ExpertOverrides)
    admission_tier: AdmissionTier = "certified_shipping"
    profiler_evidence: Maybe[ProfilerEvidence] = UNSET
    model_config: Maybe[InlineModelConfig] = UNSET

    def __post_init__(self) -> None:
        require_nonempty_str(self.model, "model")
        if self.model_config is not UNSET and not isinstance(self.model_config, InlineModelConfig):
            raise invalid_value_error(
                "model_config",
                self.model_config,
                reason="model_config must be an InlineModelConfig or UNSET.",
                suggested_fix="Pass a mapping or InlineModelConfig to with_model_config(...) / with_model(...).",
            )
        require_member(self.admission_tier, ADMISSION_TIERS, "admission_tier")

    def canonical_wire(self) -> JsonObject:
        evidence_wire: JsonValue = {UNSET_WIRE_MARKER: True} if self.profiler_evidence is UNSET else self.profiler_evidence.canonical_wire()
        model_cfg_wire: JsonValue = {UNSET_WIRE_MARKER: True} if self.model_config is UNSET else self.model_config.to_dict()
        return {
            "admission_tier": self.admission_tier,
            "env": self.env.canonical_wire(),
            "expert": self.expert.canonical_wire(),
            "hardware": self.hardware.canonical_wire(),
            "model": self.model,
            "model_config": model_cfg_wire,
            "opt": self.opt.canonical_wire(),
            "parallel": self.parallel.canonical_wire(),
            "profiler_evidence": evidence_wire,
            "speculation": self.speculation.canonical_wire(),
            "workload": self.workload.canonical_wire(),
        }

    @property
    def spec_digest(self) -> str:
        """Deterministic SHA-256 over canonical intent distinguishing UNSET vs False vs 0."""
        payload = encode_json(self.canonical_wire(), compact=True, ensure_ascii=True)
        return hashlib.sha256(payload.encode("ascii")).hexdigest()

    def validate_admission_for_production(self) -> None:
        """Enforce production admission boundaries and scheduling capacity invariants."""
        if self.admission_tier != "certified_shipping":
            raise admission_error(
                "admission_tier",
                self.admission_tier,
                reason=(
                    f"Admission tier {self.admission_tier!r} cannot enter certified production "
                    "prediction; structural_probe and counterfactual_hypothesis are quarantined."
                ),
                suggested_fix=(
                    "Use admission_tier='certified_shipping' without structural/counterfactual "
                    "overrides, or run through an explicit probe/counterfactual workflow."
                ),
            )
        if self.expert.has_structural_mutation:
            raise admission_error(
                "expert",
                self.expert,
                reason="Expert structural/hardware mutations cannot masquerade as certified_shipping.",
                suggested_fix="Set admission_tier='counterfactual_hypothesis' or remove expert overrides.",
            )
        if self.expert.collective_startup_mode == "zero":
            raise admission_error(
                "expert.collective_startup_mode",
                self.expert.collective_startup_mode,
                reason="Zero collective startup is a theoretical bound, not certified shipping.",
                suggested_fix="Use admission_tier='counterfactual_hypothesis' or collective_startup_mode='calibrated'.",
            )
        if self.speculation.allow_synthetic_gqa_draft is True:
            raise admission_error(
                "speculation.allow_synthetic_gqa_draft",
                True,
                reason="Synthetic GQA draft models cannot masquerade as certified shipping.",
                suggested_fix="Set admission_tier='counterfactual_hypothesis' or provide a real draft_model.",
            )
        if self.opt.feature_track == "target":
            raise admission_error(
                "opt.feature_track",
                self.opt.feature_track,
                reason="Ideal/target feature_track cannot claim certified_shipping admission.",
                suggested_fix="Set opt.feature_track='shipping' or admission_tier='counterfactual_hypothesis'.",
            )
        if is_set(self.profiler_evidence) and not self.profiler_evidence.no_forward_latency_leakage:
            raise admission_error(
                "profiler_evidence.no_forward_latency_leakage",
                False,
                reason="Profiler evidence with forward latency leakage is forbidden in certified shipping.",
                suggested_fix="Strip timing fields so no_forward_latency_leakage=True.",
            )
        if (
            is_set(self.workload.prompt_tokens)
            and is_set(self.workload.max_model_len)
            and self.workload.prompt_tokens > self.workload.max_model_len
        ):
            raise invalid_value_error(
                "workload.prompt_tokens",
                self.workload.prompt_tokens,
                reason=(
                    f"prompt_tokens ({self.workload.prompt_tokens}) exceeds "
                    f"max_model_len ({self.workload.max_model_len})."
                ),
                suggested_fix="Increase workload.max_model_len or reduce workload.prompt_tokens.",
                code="SIM_SPEC_CAPACITY_EXCEEDED",
            )

    def with_hardware(
        self,
        *,
        sku: str | KeepType = KEEP,
        num_devices: int | KeepType = KEEP,
        ranks_per_node: Maybe[int] | KeepType = KEEP,
        topology_preset: Maybe[str] | KeepType = KEEP,
        superpod_size: Maybe[int] | KeepType = KEEP,
    ) -> SimulationSpec:
        h = self.hardware
        return replace(self, hardware=HardwareTarget(
            sku=pick_value(sku, h.sku),
            num_devices=pick_value(num_devices, h.num_devices),
            ranks_per_node=pick_value(ranks_per_node, h.ranks_per_node),
            topology_preset=pick_value(topology_preset, h.topology_preset),
            superpod_size=pick_value(superpod_size, h.superpod_size),
        ))

    def with_parallel(
        self,
        *,
        tp: Maybe[int] | KeepType = KEEP,
        dp: Maybe[int] | KeepType = KEEP,
        ep: Maybe[int] | KeepType = KEEP,
        pp: Maybe[int] | KeepType = KEEP,
        pcp: Maybe[int] | KeepType = KEEP,
        dcp: Maybe[int] | KeepType = KEEP,
        sp: Maybe[bool] | KeepType = KEEP,
        pp_layer_partition: Maybe[tuple[int, ...]] | KeepType = KEEP,
        scoped_tp: Mapping[str, int] | Sequence[tuple[str, int]] | UnsetType | KeepType = KEEP,
        shared_expert_dp: Maybe[bool] | KeepType = KEEP,
        redundant_experts_per_rank: Maybe[int] | KeepType = KEEP,
        linear_sharding: Mapping[str, int] | Sequence[tuple[str, int]] | UnsetType | KeepType = KEEP,
        pcp_o_proj_weight_sharding: Maybe[bool] | KeepType = KEEP,
        dcp_q_replicate: Maybe[bool] | KeepType = KEEP,
    ) -> SimulationSpec:
        p = self.parallel
        return replace(self, parallel=ParallelSpec(
            tp=pick_value(tp, p.tp), dp=pick_value(dp, p.dp), ep=pick_value(ep, p.ep),
            pp=pick_value(pp, p.pp), pcp=pick_value(pcp, p.pcp), dcp=pick_value(dcp, p.dcp),
            sp=pick_value(sp, p.sp),
            pp_layer_partition=pick_value(pp_layer_partition, p.pp_layer_partition),
            scoped_tp=pick_value(coerce_int_pairs(scoped_tp), p.scoped_tp),
            shared_expert_dp=pick_value(shared_expert_dp, p.shared_expert_dp),
            redundant_experts_per_rank=pick_value(redundant_experts_per_rank, p.redundant_experts_per_rank),
            linear_sharding=pick_value(coerce_int_pairs(linear_sharding), p.linear_sharding),
            pcp_o_proj_weight_sharding=pick_value(pcp_o_proj_weight_sharding, p.pcp_o_proj_weight_sharding),
            dcp_q_replicate=pick_value(dcp_q_replicate, p.dcp_q_replicate),
        ))

    def with_env(
        self,
        *,
        stack: Maybe[str] | KeepType = KEEP,
        stack_pin: Maybe[str] | KeepType = KEEP,
        cann_version: Maybe[str] | KeepType = KEEP,
        hccl_op_expansion_mode: Maybe[HcclExpansionMode] | KeepType = KEEP,
        hccl_algorithms: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType = KEEP,
        hccl_buffsize_mib: Maybe[int] | KeepType = KEEP,
        hccl_buffsize_ep_mib: Maybe[int] | KeepType = KEEP,
        hccl_intra_roce_enable: Maybe[bool] | KeepType = KEEP,
        hccl_intra_pcie_enable: Maybe[bool] | KeepType = KEEP,
        task_queue_level: Maybe[TaskQueueLevelSpec] | KeepType = KEEP,
        allocator_settings: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType = KEEP,
        installed_providers: Maybe[frozenset[str]] | KeepType = KEEP,
        provider_evidence: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType = KEEP,
    ) -> SimulationSpec:
        e = self.env
        return replace(self, env=RuntimeEnv(
            stack=pick_value(stack, e.stack), stack_pin=pick_value(stack_pin, e.stack_pin),
            cann_version=pick_value(cann_version, e.cann_version),
            hccl_op_expansion_mode=pick_value(hccl_op_expansion_mode, e.hccl_op_expansion_mode),
            hccl_algorithms=pick_value(coerce_str_pairs(hccl_algorithms), e.hccl_algorithms),
            hccl_buffsize_mib=pick_value(hccl_buffsize_mib, e.hccl_buffsize_mib),
            hccl_buffsize_ep_mib=pick_value(hccl_buffsize_ep_mib, e.hccl_buffsize_ep_mib),
            hccl_intra_roce_enable=pick_value(hccl_intra_roce_enable, e.hccl_intra_roce_enable),
            hccl_intra_pcie_enable=pick_value(hccl_intra_pcie_enable, e.hccl_intra_pcie_enable),
            task_queue_level=pick_value(task_queue_level, e.task_queue_level),
            allocator_settings=pick_value(coerce_str_pairs(allocator_settings), e.allocator_settings),
            installed_providers=pick_value(installed_providers, e.installed_providers),
            provider_evidence=pick_value(coerce_str_pairs(provider_evidence), e.provider_evidence),
        ))

    def with_opt(
        self,
        *,
        quant: Maybe[str | QuantSpec | Mapping[str, JsonTree]] | KeepType = KEEP,
        quant_spec: Maybe[QuantSpec | Mapping[str, JsonTree]] | KeepType = KEEP,
        kv_cache_dtype: Maybe[str] | KeepType = KEEP,
        indexer_kv_dtype: Maybe[str] | KeepType = KEEP,
        graph_capture: Maybe[GraphCaptureMode] | KeepType = KEEP,
        cudagraph_capture_sizes: Maybe[tuple[int, ...]] | KeepType = KEEP,
        torch_compile: Maybe[bool] | KeepType = KEEP,
        npugraph_ex: Maybe[bool] | KeepType = KEEP,
        enable_super_kernel: Maybe[bool] | KeepType = KEEP,
        flashcomm1: Maybe[bool] | KeepType = KEEP,
        fused_mc2: Maybe[int] | KeepType = KEEP,
        prefill_mc2: Maybe[bool] | KeepType = KEEP,
        force_eplb: Maybe[bool] | KeepType = KEEP,
        mlapo: Maybe[bool] | KeepType = KEEP,
        multistream_shared_expert: Maybe[bool] | KeepType = KEEP,
        mix_placement: Maybe[bool] | KeepType = KEEP,
        sfa_dcp_sharded_indexer: Maybe[bool] | KeepType = KEEP,
        moe_comm_mode: Maybe[MoeCommModeKind] | KeepType = KEEP,
        engram_cpu_offload: Maybe[bool] | KeepType = KEEP,
        sparse_kv_offload: Maybe[bool] | KeepType = KEEP,
        feature_track: Maybe[FeatureTrackKind] | KeepType = KEEP,
    ) -> SimulationSpec:
        o = self.opt
        eff_q: Maybe[str] = o.quant
        eff_qs: Maybe[QuantSpec] = o.quant_spec
        match quant:
            case QuantSpec() | Mapping():
                coerced_q = coerce_quant_spec(quant, "opt.quant")
                eff_q, eff_qs = canonical_quant_token_for_spec(coerced_q), coerced_q
            case str():
                eff_q, eff_qs = quant, UNSET
            case UnsetType():
                eff_q = UNSET
        match quant_spec:
            case QuantSpec() | Mapping():
                eff_qs = coerce_quant_spec(quant_spec, "opt.quant_spec")
            case UnsetType():
                eff_qs = UNSET
        return replace(self, opt=OptimizationSpec(
            quant=eff_q, quant_spec=eff_qs, kv_cache_dtype=pick_value(kv_cache_dtype, o.kv_cache_dtype),
            indexer_kv_dtype=pick_value(indexer_kv_dtype, o.indexer_kv_dtype),
            graph_capture=pick_value(graph_capture, o.graph_capture),
            cudagraph_capture_sizes=pick_value(cudagraph_capture_sizes, o.cudagraph_capture_sizes),
            torch_compile=pick_value(torch_compile, o.torch_compile), npugraph_ex=pick_value(npugraph_ex, o.npugraph_ex),
            enable_super_kernel=pick_value(enable_super_kernel, o.enable_super_kernel),
            flashcomm1=pick_value(flashcomm1, o.flashcomm1), fused_mc2=pick_value(fused_mc2, o.fused_mc2),
            prefill_mc2=pick_value(prefill_mc2, o.prefill_mc2), force_eplb=pick_value(force_eplb, o.force_eplb),
            mlapo=pick_value(mlapo, o.mlapo),
            multistream_shared_expert=pick_value(multistream_shared_expert, o.multistream_shared_expert),
            mix_placement=pick_value(mix_placement, o.mix_placement),
            sfa_dcp_sharded_indexer=pick_value(sfa_dcp_sharded_indexer, o.sfa_dcp_sharded_indexer),
            moe_comm_mode=pick_value(moe_comm_mode, o.moe_comm_mode),
            engram_cpu_offload=pick_value(engram_cpu_offload, o.engram_cpu_offload),
            sparse_kv_offload=pick_value(sparse_kv_offload, o.sparse_kv_offload),
            feature_track=pick_value(feature_track, o.feature_track),
        ))

    def with_speculation(
        self,
        *,
        method: Maybe[SpeculationMethod | SpeculationMethodAlias] | KeepType = KEEP,
        draft_model: Maybe[str] | KeepType = KEEP,
        proposal_tokens: Maybe[int] | KeepType = KEEP,
        acceptance_length: Maybe[float] | KeepType = KEEP,
        observed_acceptance_length: Maybe[float] | KeepType = KEEP,
        draft_max_model_len: Maybe[int] | KeepType = KEEP,
        draft_enforce_eager: Maybe[bool] | KeepType = KEEP,
        recover_ssm: Maybe[bool] | KeepType = KEEP,
        allow_synthetic_gqa_draft: Maybe[bool] | KeepType = KEEP,
    ) -> SimulationSpec:
        s = self.speculation
        eff_method: Maybe[SpeculationMethod] = (
            s.method if isinstance(method, KeepType)
            else (UNSET if isinstance(method, UnsetType) else normalize_speculation_method(method, "speculation.method")[0])
        )
        return replace(self, speculation=SpeculationSpec(
            method=eff_method, draft_model=pick_value(draft_model, s.draft_model),
            proposal_tokens=pick_value(proposal_tokens, s.proposal_tokens),
            acceptance_length=pick_value(acceptance_length, s.acceptance_length),
            observed_acceptance_length=pick_value(observed_acceptance_length, s.observed_acceptance_length),
            draft_max_model_len=pick_value(draft_max_model_len, s.draft_max_model_len),
            draft_enforce_eager=pick_value(draft_enforce_eager, s.draft_enforce_eager),
            recover_ssm=pick_value(recover_ssm, s.recover_ssm),
            allow_synthetic_gqa_draft=pick_value(allow_synthetic_gqa_draft, s.allow_synthetic_gqa_draft),
        ))

    def with_workload(
        self,
        *,
        prompt_tokens: Maybe[int] | KeepType = KEEP,
        output_tokens: Maybe[int] | KeepType = KEEP,
        concurrency: Maybe[int] | KeepType = KEEP,
        prefix_tokens: Maybe[int] | KeepType = KEEP,
        arrival_gap_ms: Maybe[float] | KeepType = KEEP,
        block_size: Maybe[int] | KeepType = KEEP,
        max_model_len: Maybe[int] | KeepType = KEEP,
        max_num_seqs: Maybe[int] | KeepType = KEEP,
        max_num_batched_tokens: Maybe[int] | KeepType = KEEP,
        chunked_prefill: Maybe[bool] | KeepType = KEEP,
        async_scheduling: Maybe[bool] | KeepType = KEEP,
        role: Maybe[WorkloadRole] | KeepType = KEEP,
        ttft_slo_ms: Maybe[float] | KeepType = KEEP,
        tpot_slo_ms: Maybe[float] | KeepType = KEEP,
        pd_kv_transfer: Maybe[str] | KeepType = KEEP,
        prefix_cache: Maybe[bool] | KeepType = KEEP,
        recompute_scheduler_enable: Maybe[bool] | KeepType = KEEP,
        moe_routing_assumption: Maybe[MoeRoutingAssumptionKind] | KeepType = KEEP,
        moe_routing_phase: Maybe[int] | KeepType = KEEP,
    ) -> SimulationSpec:
        w = self.workload
        phase_val: Maybe[int] = w.moe_routing_phase if isinstance(moe_routing_phase, KeepType) else moe_routing_phase
        return replace(self, workload=WorkloadSpec(
            prompt_tokens=pick_value(prompt_tokens, w.prompt_tokens),
            output_tokens=pick_value(output_tokens, w.output_tokens),
            concurrency=pick_value(concurrency, w.concurrency),
            prefix_tokens=pick_value(prefix_tokens, w.prefix_tokens),
            arrival_gap_ms=pick_value(arrival_gap_ms, w.arrival_gap_ms),
            block_size=pick_value(block_size, w.block_size),
            max_model_len=pick_value(max_model_len, w.max_model_len),
            max_num_seqs=pick_value(max_num_seqs, w.max_num_seqs),
            max_num_batched_tokens=pick_value(max_num_batched_tokens, w.max_num_batched_tokens),
            chunked_prefill=pick_value(chunked_prefill, w.chunked_prefill),
            async_scheduling=pick_value(async_scheduling, w.async_scheduling),
            role=pick_value(role, w.role),
            ttft_slo_ms=pick_value(ttft_slo_ms, w.ttft_slo_ms),
            tpot_slo_ms=pick_value(tpot_slo_ms, w.tpot_slo_ms),
            pd_kv_transfer=pick_value(pd_kv_transfer, w.pd_kv_transfer),
            prefix_cache=pick_value(prefix_cache, w.prefix_cache),
            recompute_scheduler_enable=pick_value(recompute_scheduler_enable, w.recompute_scheduler_enable),
            moe_routing_assumption=pick_value(moe_routing_assumption, w.moe_routing_assumption),
            moe_routing_phase=phase_val,
        ))

    def with_expert(
        self,
        *,
        layers: Maybe[int] | KeepType = KEEP,
        n_routed_experts: Maybe[int] | KeepType = KEEP,
        num_experts_per_tok: Maybe[int] | KeepType = KEEP,
        promote_dense_to_moe: Maybe[bool] | KeepType = KEEP,
        language_model_only: Maybe[bool] | KeepType = KEEP,
        collective_startup_mode: Maybe[CollectiveStartupMode] | KeepType = KEEP,
        matrix_compute_policy: Maybe[MatrixComputePolicy] | KeepType = KEEP,
        hardware_derivation: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType = KEEP,
        fabric_overrides: Mapping[str, float] | Sequence[tuple[str, float]] | UnsetType | KeepType = KEEP,
        diffusion_options: Mapping[str, str] | Sequence[tuple[str, str]] | UnsetType | KeepType = KEEP,
    ) -> SimulationSpec:
        x = self.expert
        return replace(self, expert=ExpertOverrides(
            layers=pick_value(layers, x.layers),
            n_routed_experts=pick_value(n_routed_experts, x.n_routed_experts),
            num_experts_per_tok=pick_value(num_experts_per_tok, x.num_experts_per_tok),
            promote_dense_to_moe=pick_value(promote_dense_to_moe, x.promote_dense_to_moe),
            language_model_only=pick_value(language_model_only, x.language_model_only),
            collective_startup_mode=pick_value(collective_startup_mode, x.collective_startup_mode),
            matrix_compute_policy=pick_value(matrix_compute_policy, x.matrix_compute_policy),
            hardware_derivation=pick_value(coerce_str_pairs(hardware_derivation), x.hardware_derivation),
            fabric_overrides=pick_value(coerce_float_pairs(fabric_overrides), x.fabric_overrides),
            diffusion_options=pick_value(coerce_str_pairs(diffusion_options), x.diffusion_options),
        ))

    def with_model(self, model: str | InlineModelConfig | Mapping[str, JsonTree]) -> SimulationSpec:
        if isinstance(model, str):
            return replace(self, model=model, model_config=UNSET)
        cfg = model if isinstance(model, InlineModelConfig) else InlineModelConfig.from_mapping(model, path="model")
        return replace(self, model=cfg.name, model_config=cfg)

    def with_model_config(self, model_config: Maybe[InlineModelConfig | Mapping[str, JsonTree]]) -> SimulationSpec:
        if isinstance(model_config, UnsetType):
            return replace(self, model_config=UNSET)
        cfg = model_config if isinstance(model_config, InlineModelConfig) else InlineModelConfig.from_mapping(model_config, path="model_config")
        return replace(self, model_config=cfg)

    def with_admission_tier(self, admission_tier: AdmissionTier) -> SimulationSpec:
        return replace(self, admission_tier=admission_tier)

    def with_profiler_evidence(self, profiler_evidence: Maybe[ProfilerEvidence]) -> SimulationSpec:
        return replace(self, profiler_evidence=profiler_evidence)


__all__ = [
    "AdmissionTier", "CollectiveStartupMode", "DecodeRequest", "DenoiseRequest",
    "ExpertOverrides", "FeatureTrackKind", "GraphCaptureMode", "HardwareTarget",
    "HcclExpansionMode", "InlineModelConfig", "MatrixComputePolicy", "MoeCommModeKind",
    "MoeRoutingAssumptionKind", "OptimizationSpec", "ParallelSpec", "PrefillRequest", "ProfilerEvidence",
    "ProfilerSequenceEvidence", "ProfilerStepEvidence", "ProfilerStepPhase",
    "ProfilerStepScope", "RequestView", "RuntimeEnv", "SimulationSpec",
    "SpeculationMethod", "SpeculationMethodAlias", "SpeculationSpec",
    "StepWorkloadRequest", "TaskQueueLevelSpec", "VerifyRequest", "WorkloadRole",
    "WorkloadSpec",
]
