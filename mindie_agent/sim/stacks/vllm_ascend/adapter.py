# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""vLLM-Ascend ``RuntimeStackAdapter`` implementation.

[Role] Implement the authoritative ``RuntimeStackAdapter`` plugin for
  ``vllm-ascend``:
  - ``capabilities()`` declaring strict LLM/VLM scope (explicitly rejecting
    Diffusion/DiT with ``ModelingError("stack_domain_mismatch:...")``),
  - ``default_checkpoint_for()`` delegating to pure checkpoint registry,
  - ``resolve_options()`` separating requested vs effective mechanisms,
    ACLGraph ``CaptureBucketRule``, strict speculative rules, RecoverSSM,
    MC2/MSO mutex, and per-die ``StreamOverlapPolicy``,
  - ``resolve_quant_instantiation()`` delegating to 1:1 ``quant_policy``,
  - ``select_lowering_plan()`` emitting full ``StackLoweringPlan`` +
    ``StackTrackSpec`` + ``SchedulingContract`` with strict ``StackTrack``
    enforcement and ``ProbedAbiRegistry``-grounded lowering,
  - ``plan_iteration()`` providing live one-step continuous batching without
    ``1 + 2*K`` double-counting or pre-frontend capture padding,
  - ``launch_codec`` exposing ``VllmAscendLaunchCodec``.
[Invariants] Zero imports from ``mindie_sim.export`` or ``mindie_sim.compose``
  (AG010). Zero per-model-name executable branches (AG014). Zero silent FIA
  clamping, zero hardcoded STARS ns floors, zero blind MLA Prolog / A5-only
  AttnRes / quantized indexer overrides.
[Timeouts & Locks] Pure in-memory resolution over frozen schema contracts; no
  locks or network I/O.
[Side-Effect Policy] Stateless adapter returning fresh immutable records.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import takewhile
from pathlib import Path
from typing import Literal, TypeVar

from mindie_agent.contracts.abi_registry.vllm_ascend_csrc import SHARDED_QUANT_INDEXER_ABI
from mindie_agent.contracts.ir.capability import (
    QualificationContext,
    QualifiedPolicy,
    ResolvedCaptureDomainBinding,
    ResolvedDeploymentBinding,
)
from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.ir.types import DeploymentRole, KvTransferProtocol, Phase
from mindie_agent.contracts.stage_e_admission import STAGE_E_OFFICIAL_TRACK_PINS, StackReleasePin
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.catalog.cache_format import packed_scale_type as _catalog_packed_scale_type
from mindie_agent.sim.catalog.context_parallel import is_v41_replicated_cache_model
from mindie_agent.sim.catalog.draft_spec import (
    canonical_speculative_method,
    is_supported_speculative_method,
)
from mindie_agent.sim.catalog.expert_slots import (
    NGP18_REASON,
    SP_MOE_PIPELINE_REASON,
    a5_w8a8_dynamic_level3,
    flashcomm1_pipeline_supported,
)
from mindie_agent.sim.catalog.ops import compute_dtype_for, precision_abi_for_gemm
from mindie_agent.sim.catalog.paired_sfa import execution as _catalog_paired_sfa_execution
from mindie_agent.sim.catalog.paired_sfa import validate_dcp_cache
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.hub.abi_resolver import (
    gdn_chunk64_supported,
    is_shipping_abi_available,
    mqsmla_heads_supported,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.feature_resolver import model_uses_sfa_sparse
from mindie_agent.sim.hub.hardware_env import (
    decode_hccl_expansion_mode,
    primitive_calibration_target,
)
from mindie_agent.sim.ir.comm_group_algebra import validate_fine_grained_tp_groups
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.ir.stack_protocol import EMPTY_LAUNCH_RUNTIME, LaunchPlan, LaunchRuntimeByRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.primitives.loader import (
    active_stars_primitive_table,
    bind_loaded_primitive_table,
    bind_primitive_table,
)
from mindie_agent.sim.schema.case import (
    ProviderPackageDeclaration,
    RuntimeShardingOverrides,
    RuntimeSpeculativeInput,
    Software,
)
from mindie_agent.sim.schema.checkpoint import CheckpointQuantMap
from mindie_agent.sim.schema.common import ModelingError, UnsupportedDcpError, dtype_bytes
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_wire import (
    is_wire_null,
    project_json,
    wire_array,
    wire_integer,
    wire_mapping,
    wire_number,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.operators import KernelReadiness
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.speculative import SpeculativeSpec
from mindie_agent.sim.schema.stack import (
    PD_TRANSFER_MODES,
    PD_TRANSPORT_KINDS,
    STACK_OPTIMIZATION_MODES,
    STACK_TRACKS,
    CacheStateABI,
    CaptureBucketRule,
    FrameworkRewriteKind,
    IterationDecision,
    IterationSchedulerState,
    LaunchConfigCodec,
    LaunchConfigIngress,
    ManifestBinding,
    PdKvTransferSpec,
    PdLayerTransferEdge,
    PiecewiseSplitPoint,
    RecipeLoweringBinding,
    ResolvedStackOptions,
    RewriteTrack,
    RuntimeQuantPlan,
    SchedulerDone,
    SchedulingContract,
    SpeculativeCompanionPolicy,
    StackCapabilitySpec,
    StackLoweringPlan,
    StackOptimizationMode,
    StackPairs,
    StackRuntimePolicy,
    StackTrack,
    StackTrackSpec,
    StackValue,
    StarsSubmitPolicy,
    StreamLaneBudget,
    StreamOverlapPolicy,
    StreamSyncEdge,
    WaitForEvent,
    _MlaPrologSupport,
    validate_index_cache_page_geometry,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from ..protocol import manifest_capabilities, stack_label, stack_partition
from .capability_catalog import (
    DEFAULT_STACK_REVISION,
    STACK_ID,
    AscendDeploymentBinding,
    FrameworkCapabilityCatalog,
    capability_catalog,
    eligible_qwen4_exp_builders,
    force_eplb_mode,
    qualify_policy,
    resolve_deployment_binding,
)
from .checkpoint_registry import (
    QWEN4_EXP_ARCHITECTURES,
    QWEN4_EXP_MODEL_TYPES,
    RC1_UNPREFIXED_EMBEDDING_ARCHITECTURES,
)
from .config_solver import (
    DCP_REJECTION_REASON,
    AscendConfigContext,
    AscendConfigEnvironment,
    AscendModelFacts,
    AscendSpeculativeFacts,
    AscendTransferFacts,
    ConfigCapabilityGap,
    ExactBuiltinConfigValue,
    PackageEvidence,
    RejectedConfigError,
    VllmAscendResolvedConfig,
    resolve_vllm_ascend_config,
)
from .launch_codec import (
    VllmAscendLaunchCodec,
    parse_pp_layer_partition,
    parse_runtime_env_semantics,
)
from .profiles import (
    A2_A3_INT_ONLY_FAMILIES,
    FUSED_MC2_DISABLED,
    FUSED_MC2_MEGAMOE_ROUTED,
    VLLM_ASCEND_STACK_ID,
    default_checkpoint_repo,
    extract_model_capabilities,
    gqa_c8_quantization,
    hardware_backend_kind,
    infer_model_workload_domain,
    load_vllm_ascend_manifest,
    normalize_hw_family,
    resolve_fused_mc2_and_mso,
    resolve_manifest_bindings,
    shipping_collective_policy,
    simulation_config,
    validate_a3_colocated_mla_int8_kv,
    validate_mc2_hardware_guards,
    validate_qsa_stack_release,
)
from .quant_policy import (
    DEFAULT_KV_BLOCK_SIZE,
    MXFP_GROUP_SIZE,
    VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE,
    instantiate_runtime_quant_plan,
    parse_recover_ssm_kv_transfer,
    resolve_vllm_ascend_index_kernel_block_size,
)
from .speculative import (
    ASCEND_V2_REJECTED_SPECULATIVE_METHODS,
    DEFAULT_MAX_NUM_SEQS,
    NONCAUSAL_BLOCK_DRAFT_METHODS,
    build_capture_bucket_rule,
    build_post_accept_commits,
    draft_invocation_count_for_method,
    is_hybrid_recurrent_model,
    mtp_lm_head_allgather,
    resolve_recover_ssm_policy,
    validate_aclgraph_capture_sizes,
    validate_fia_speculative_tokens,
)
from .wire import normalize_runtime_wire

DEFAULT_STARS_FIFO_LANES = 4
DEFAULT_STARS_QUEUE_DEPTH = 32
DEFAULT_PD_RECEIVE_CREDITS = 4
MSO_AUX_AIC_DIVISOR = 4
MSO_AUX_AIV_DIVISOR = 4
MIN_STREAM_CORES = 1
NS_PER_US = 1000.0
_QLI_NATIVE_HEAD_DIM = 128
_QLI_NATIVE_HEADS = 64
_QLI_ARCH35_HEAD_COUNTS = frozenset({32, 64})
_QLI_NATIVE_TOPK_MAX = 2048
_QLI_NATIVE_COMPRESS_MAX = 128
_KDA_NATIVE_KEY_WIDTH = 128
_KDA_NATIVE_VALUE_WIDTHS = frozenset({128, 256})
_KDA_NATIVE_MAX_VALUE_HEADS = 256
_KDA_NATIVE_STATE_DTYPES = frozenset({"bf16", "fp32"})
_KDA_DECODE_MAX_QUERY_TOKENS = 8
_GDN_A5_MAX_QUERY_TOKENS = 8
_GDN_SPECULATIVE_MIN_QUERY_TOKENS = 2
_MOE_DYNAMIC_DEFAULT_MAX_SEQS = 512
# vLLM-Ascend's A2 CAPACITY_AND_EXPERT_DENSITY policy.
_A2_MC2_MIN_EP_WORLD_SIZE = 16
_A2_MC2_MAX_EXPERTS_PER_RANK = 24
_SCOPED_TP_FIELDS = {
    "lmhead_tp": "lmhead_tensor_parallel_size",
    "embedding_tp": "embedding_tensor_parallel_size",
    "oproj_tp": "oproj_tensor_parallel_size",
    "mlp_tp": "mlp_tensor_parallel_size",
    "qkv_iproj_tp": "qkv_iproj_tensor_parallel_size",
    "g_proj_tp": "gproj_tensor_parallel_size",
    "shared_expert_tp": "shared_expert_tensor_parallel_size",
}
_SCOPED_LINEAR_ROLES = {
    "shared_expert_tp": LinearShardingRole.SHARED_EXPERT,
    "qkv_iproj_tp": LinearShardingRole.LINEAR_ATTENTION,
    "g_proj_tp": LinearShardingRole.ATTENTION_INPUT,
    "oproj_tp": LinearShardingRole.ATTENTION_OUTPUT,
    "mlp_tp": LinearShardingRole.DENSE_MLP,
    "lmhead_tp": LinearShardingRole.LOGITS,
}
_KDA_BFG_PORT_ROLES = (
    "kda.b_proj", "kda.f_a_proj", "kda.f_b_proj", "kda.f_proj", "kda.g_proj",
    "b_proj", "f_a_proj", "f_b_proj", "f_proj", "g_proj",
)
_KDA_QKV_PORT_ROLES = (
    "kda.q_proj", "kda.k_proj", "kda.v_proj", "q_proj", "k_proj", "v_proj",
)

_ALL_FRAMEWORK_REWRITES: tuple[FrameworkRewriteKind, ...] = (
    "merge_sibling_projections",
    "bind_shipping_op",
    "multistream_overlap",
    "eliminate_graph_break",
)
_MODELING_REWRITE_TRACKS: tuple[RewriteTrack, ...] = (
    "config", "framework", "kernel_new", "kernel_tune",
)
_MODELING_READINESS: frozenset[KernelReadiness] = frozenset({
    "shipping", "proposed_pr", "synthesized_target", "tiler_extension",
})
_SIMULATION_REWRITE_TRACKS: tuple[RewriteTrack, ...] = ("config",)
_PD_ROLES = frozenset({"pd_disaggregated", "pd_prefill", "pd_decode"})
_VALID_ROLES = frozenset({"colocated", "pd_disaggregated", "pd_prefill", "pd_decode"})
_BASELINE_CONFIG_FIELDS = frozenset({
    "kv_trace", "mc2_comm_alg", "enable_mc2_hierarchy_comm", "enable_kvpp", "enable_kv_nz",
    "enable_force_eplb", "enable_mlapo", "enable_prefill_mc2", "enable_shared_expert_dp",
    "enable_pcp_o_proj_weight_sharding", "enable_pcp_embedding_lmhead_weight_sharding", "mix_placement",
    "eplb_config", "quantized_all_reduce_config", "xlite_graph_config", "scheduler_config",
})
_VALID_KV_DTYPE_TOKENS = frozenset({
    "auto", "none", "float", "bf16", "bfloat16", "fp16", "float16",
    "int8", "c8", "kv_c8", "int8_dynamic", "int8_sym", "faquant", "fakquant", "turboquant_4bit_nc",
    "fp8", "fp8_e4m3", "fp8_dynamic", "mxfp8", "mxfp8_dynamic", "w8a8_mxfp8",
    "qk_mxfp8_dynamic_v_mxfp8_per_channel", "mxfp8_kv", "mxfp8_per_channel",
})
_A5_ONLY_KV_DTYPE_TOKENS = frozenset({
    "fp8", "fp8_e4m3", "fp8_dynamic", "mxfp8", "mxfp8_dynamic", "w8a8_mxfp8",
    "qk_mxfp8_dynamic_v_mxfp8_per_channel", "mxfp8_kv", "mxfp8_per_channel",
})


def _ensure_supported_domain(model: ModelSpec) -> str:
    domain = infer_model_workload_domain(model)
    if domain not in {"llm", "vlm"}:
        raise ModelingError(
            f"stack_domain_mismatch:stack={VLLM_ASCEND_STACK_ID}:model={model.name}:"
            f"domain={domain}:supported=llm,vlm"
        )
    return domain


def _ensure_supported_hardware(hardware: Hardware) -> str:
    backend = hardware_backend_kind(hardware)
    if backend != "ascend":
        raise ModelingError(
            f"stack_hardware_unsupported:stack={VLLM_ASCEND_STACK_ID}:backend={backend}:supported=ascend"
        )
    return normalize_hw_family(hardware)


def _option_text(fields: Mapping[str, JsonValue], key: str, default: str = "") -> str:
    raw = fields.get(key, JsonNull.NULL)
    return default if not raw or is_wire_null(raw) else str(raw).strip()


def _option_int(fields: Mapping[str, JsonValue], key: str, default: int) -> int:
    raw = fields.get(key, JsonNull.NULL)
    return default if not raw or is_wire_null(raw) else wire_integer(raw, key)


def _option_flag(fields: Mapping[str, JsonValue], key: str, default: bool) -> bool:
    raw = fields.get(key, default)
    return bool(raw) and not is_wire_null(raw)


def _option_array(fields: Mapping[str, JsonValue], key: str) -> Sequence[JsonValue]:
    raw = fields.get(key, JsonNull.NULL)
    return () if not raw or is_wire_null(raw) else wire_array(raw, key)


def _option_record(fields: Mapping[str, JsonValue], key: str) -> JsonObject:
    raw = fields.get(key, JsonNull.NULL)
    return {} if not raw or is_wire_null(raw) else wire_mapping(raw, key)


def _fine_grained_tp_options(
    config: JsonObject, requested: Mapping[str, JsonValue], parallel: ParallelSpec, role: str,
) -> dict[str, int]:
    scoped = wire_mapping(requested["scoped_tp_config"], "scoped_tp_config") if "scoped_tp_config" in requested else {}
    if not scoped and "finegrained_tp_config" not in config:
        return {}
    fields = _SCOPED_TP_FIELDS
    additional = wire_mapping(config["finegrained_tp_config"], "finegrained_tp_config") if "finegrained_tp_config" in config else {}
    fine = {}
    for options in (scoped, additional):
        for key, value in options.items():
            if key in fields:
                fine[fields[key]] = value
            else:
                fine[key] = value
    for key in fields.values():
        if key not in fine:
            continue
        raw_width = fine[key]
        width = wire_integer(raw_width, key)
        if width < 0:
            raise ModelingError(f"fine_grained_tp_width_invalid:{key}={width}")
        if width > 1:
            validate_fine_grained_tp_groups(parallel.rank_lattice, width)
            if parallel.dp % width:
                raise ModelingError(f"local_tp_width_not_divisor_of_dp:{width}!|{parallel.dp}")
    config["finegrained_tp_config"] = fine
    if role == "pd_decode" and any(
        type(width) is int and width > 1
        for key, width in scoped.items()
        if key in {
            "oproj_tp", "mlp_tp", "g_proj_tp", "shared_expert_tp",
            fields["oproj_tp"], fields["mlp_tp"], fields["g_proj_tp"], fields["shared_expert_tp"],
        }
    ):
        config.setdefault("scheduler_config", {"recompute_scheduler_enable": True})
    return {}


def _fact_value(values: tuple[tuple[str, JsonValue], ...], key: str) -> JsonValue:
    return next((item for field, item in reversed(values) if field == key), JsonNull.NULL)


_QwenSpeculator = Literal["none", "AscendMTPSpeculator", "NgramGPUSpeculator", "other"]
_QwenSteadyBranch = Literal["none", "steady_copy_plus_wait", "steady_eligible_no_copy_skip"]


@dataclass(frozen=True, slots=True)
class Qwen4ExpLengthSyncDecision:
    applies: bool
    can_skip_cpu_length_sync: bool
    speculator_class: _QwenSpeculator
    init_sync_required: bool
    steady_branch: _QwenSteadyBranch
    sparse_kv_offload_rejected_reason: str = ""

    def to_dict(self) -> JsonObject:
        return {
            "applies": self.applies,
            "can_skip_cpu_length_sync": self.can_skip_cpu_length_sync,
            "speculator_class": self.speculator_class,
            "init_sync_required": self.init_sync_required,
            "steady_branch": self.steady_branch,
            "sparse_kv_offload_rejected_reason": self.sparse_kv_offload_rejected_reason,
        }


def resolve_qwen4_exp_length_sync(
    model: ModelSpec, *, hardware: str, speculator_class: _QwenSpeculator, pcp: int, dcp: int,
    sparse_kv_offload_enabled: bool = False, pp_exact_count_override: bool = False,
    realtime_multimodal_encoder: bool = False, eligible_builders: bool,
    init_sync_stream_available: bool = True,
) -> Qwen4ExpLengthSyncDecision:
    architecture = _fact_value(model.catalog_facts, "architectures")
    model_type = _fact_value(model.catalog_facts, "model_type")
    applies = (
        any(name in QWEN4_EXP_ARCHITECTURES for name in architecture)
        if isinstance(architecture, (list, tuple)) and architecture
        else isinstance(model_type, str) and model_type in QWEN4_EXP_MODEL_TYPES
    )
    if not applies:
        return Qwen4ExpLengthSyncDecision(False, False, speculator_class, False, "none")
    rejected = ""
    if sparse_kv_offload_enabled:
        if hardware == "a5":
            rejected = "P-22:sparse_kv_offload_a2_a3_only"
        elif not _uncompressed_index_topk(model):
            rejected = "P-22:sparse_kv_offload_requires_uncompressed_index_topk"
    skip = (
        speculator_class == "AscendMTPSpeculator" and pcp == dcp == 1
        and not (sparse_kv_offload_enabled or pp_exact_count_override or realtime_multimodal_encoder)
        and eligible_builders and init_sync_stream_available
    )
    branch: _QwenSteadyBranch = "none"
    if not rejected and speculator_class != "none":
        branch = "steady_eligible_no_copy_skip" if skip else "steady_copy_plus_wait"
    return Qwen4ExpLengthSyncDecision(True, skip, speculator_class, skip, branch, rejected)


def _uncompressed_index_topk(model: ModelSpec) -> int:
    if any(layer.compress_ratio > 0 for layer in model.layer_plans):
        return 0
    # QSA top-k is an attention geometry parameter, not HF's index_topk field.
    declared = _fact_value(model.catalog_facts, "index_topk")
    return declared if isinstance(declared, int) and not isinstance(declared, bool) and declared > 0 else 0


def _qwen4_exp_decision(
    model: ModelSpec, *, hw: str, parallel: ParallelSpec, requested: Mapping[str, JsonValue], method: str,
) -> Qwen4ExpLengthSyncDecision:
    if not _option_flag(requested, "use_v2_model_runner", True):
        method = ""
    speculator: _QwenSpeculator = "none"
    if method == "mtp":
        speculator = "AscendMTPSpeculator"
    elif method in {"ngram", "ngram_gpu"}:
        speculator = "NgramGPUSpeculator"
    elif method:
        speculator = "other"
    sparse = requested.get("sparse_kv_offload", requested.get("kv_offload", JsonNull.NULL))
    sparse_requested = _option_flag(sparse, "enabled", True) if isinstance(sparse, dict) else (
        sparse is not False and sparse is not JsonNull.NULL
    )
    if "sparse_kv_offload" not in requested and isinstance(sparse, dict):
        sparse_requested = sparse_requested and bool(sparse.keys() - _GENERAL_TIER_OFFLOAD_KEYS)
    draft = model.auxiliary.value.mtp if model.auxiliary.present else EMPTY_SLOT
    eligible = eligible_qwen4_exp_builders(model.layer_plans) and (
        draft.present and eligible_qwen4_exp_builders(draft.value.layer_plans)
    )
    return resolve_qwen4_exp_length_sync(
        model, hardware=hw, speculator_class=speculator, pcp=parallel.pcp, dcp=parallel.cp,
        sparse_kv_offload_enabled=sparse_requested,
        pp_exact_count_override=_option_flag(requested, "pp_exact_count_override", False),
        realtime_multimodal_encoder=_option_flag(requested, "realtime_multimodal_encoder", False),
        eligible_builders=(
            eligible and _option_flag(requested, "qwen4_exp_eligible_builders", True)
            and _option_flag(requested, "qwen4_exp_ascend_qsa_implementation", True)
        ),
        init_sync_stream_available=_option_flag(requested, "qwen4_exp_init_sync_stream_available", True),
    )


def _hardware_arch(hw: str) -> Literal["a2", "a3", "a5"]:
    match hw:
        case "a2" | "a3" | "a5":
            return hw
    raise ModelingError(f"ascend_config_hardware_unsupported:{hw}")


def _resolve_provider_packages(
    requested: Mapping[str, JsonValue],
    *,
    track: StackTrack,
    modeled_megamoe: bool,
    modeled_mqsmla_dsl: bool = False,
) -> ProviderPackageDeclaration:
    default_list: list[str] = []
    if track != "eager" and (modeled_megamoe or modeled_mqsmla_dsl) and not _option_flag(requested, "installed_providers_declared", False):
        manifest = load_vllm_ascend_manifest()
        revision = _option_text(requested, "stack_revision") or _option_text(
            requested, "stack_version", DEFAULT_STACK_REVISION,
        )
        official_revision = revision in {
            DEFAULT_STACK_REVISION, _option_text(manifest, "manifest_revision"), *STAGE_E_OFFICIAL_TRACK_PINS,
        }
        if official_revision and modeled_megamoe and _option_text(manifest, "cann_ops_transformer_revision"):
            default_list.append("cann_ops_transformer")
        if official_revision and modeled_mqsmla_dsl:
            default_list.append("tilelang")
    return ProviderPackageDeclaration.from_layers(
        _option_record(requested, "va_env"), _option_record(requested, "metadata"), requested,
        _option_record(requested, "env_vars"), _option_record(requested, "runtime_env"),
        default_providers=tuple(default_list),
    )


def _solve_additional_config(
    model: ModelSpec, parallel: ParallelSpec, *, hw: str, role: str, capture: CaptureBucketRule,
    requested: Mapping[str, JsonValue], spec_method: str, spec_k: int, draft_eager: bool, kv_dtype: str,
    sp: Slot[bool], raw: JsonValue, providers: ProviderPackageDeclaration, stack_revision: str,
) -> VllmAscendResolvedConfig:
    arch = _hardware_arch(hw)
    model_facts = dict(model.catalog_facts)
    architectures = tuple(
        name for name in _option_array(model_facts, "architectures") if isinstance(name, str)
    )
    raw_q = _option_text(requested, "target_quant_projection") or (model.quant.value.name if model.quant.present else "")
    low_q = raw_q.lower()
    if low_q in {"w8a8c8", "w8a8+w8a8_dynamic"}:
        quant_name = "w8a8_dynamic"
    elif low_q in {"w4a8c8", "w8a8+w4a8_dynamic"}:
        quant_name = "w4a8_dynamic"
    else:
        quant_name = raw_q
    topk = _uncompressed_index_topk(model)
    context = AscendConfigContext(
        hardware=arch,
        tp=parallel.tp, dp=parallel.dp, pp=parallel.pp, pcp=parallel.pcp, dcp=parallel.cp,
        expert_parallel=parallel.ep > 1,
        model=AscendModelFacts(
            is_moe=model.num_experts > 0 or any(layer.ffn == "moe" for layer in model.layer_plans),
            has_shared_expert=model.num_shared_experts > 0 or any(layer.num_shared_experts > 0 for layer in model.layer_plans),
            has_gated_shared_expert=any(layer.ffn == "moe" and layer.shared_expert_gate for layer in model.layer_plans),
            hidden_size=model.hidden_size,
            moe_intermediate_size=max((layer.moe_intermediate_size for layer in model.layer_plans), default=0),
            routed_expert_hidden_size=_option_int(model_facts, "routed_expert_hidden_size", 0) or None,
            num_experts=model.num_experts, top_k=model.top_k, architectures=architectures,
            quantization=(
                quant_name if quant_name and quant_name.lower() not in {"bf16", "fp16", "fp32", "none"}
                else None
            ),
            model_type=_option_text(model_facts, "model_type"),
            kda_heads=next((layer.linear_heads for layer in model.layer_plans if layer.attention == "kda"), 0),
            gproj_head_counts=tuple(sorted({
                layer.linear_heads if layer.attention == "kda" else layer.num_heads
                for layer in model.layer_plans if layer.attention == "kda" or (layer.indexer and layer.mla_output_gate)
            })),
            supports_mla=model.mla.present or model.attention == "mla" or any(layer.attention == "mla" for layer in model.layer_plans),
            sparse_index_topk=topk or None,
            sfa_sparse=model_uses_sfa_sparse(model),
            paired_sfa=model.cache_policy.cache_allocator == "paired_sfa",
            compressed_index=any(layer.compress_ratio > 0 for layer in model.layer_plans),
            kpool_indexer=any(layer.index_kpool > 1 for layer in model.layer_plans),
            kv_heads=model.num_kv_heads,
        ),
        enforce_eager=capture.mode == "none",
        graph_mode=capture.mode,
        capture_sizes=(*capture.full_keys, *capture.piecewise_keys),
        max_num_batched_tokens=_option_int(requested, "max_num_batched_tokens", 0),
        max_num_seqs=_option_int(requested, "max_num_seqs", DEFAULT_MAX_NUM_SEQS),
        speculative=AscendSpeculativeFacts(spec_method, spec_k, enforce_eager=draft_eager) if spec_k else None,
        transfer=None if role == "colocated" else AscendTransferFacts(
            consumer=role == "pd_decode",
            gqa_c8_quantization=gqa_c8_quantization(
                model, kv_dtype, explicit=_option_flag(requested, "kv_cache_dtype_explicit", False),
            ),
        ),
        kv_cache_dtype=kv_dtype, indexer_kv_dtype=_option_text(requested, "indexer_kv_dtype", "auto"),
        enable_batch_sharded_sampling=_option_flag(requested, "enable_batch_sharded_sampling", False),
        stack_revision=stack_revision,
    )
    environment = _option_record(requested, "env_vars")
    flashcomm_env = _option_text(environment, "VLLM_ASCEND_ENABLE_FLASHCOMM1", "0")
    if sp.present and isinstance(raw, dict):
        # The solver combines the additional-config flag and environment.
        raw = {**raw, "enable_flashcomm1": sp.value}
        flashcomm_env = "1" if sp.value else "0"
    # This is the JSON wire boundary. Native solver callers pass exact builtins.
    def decode_wire(value: JsonValue) -> ExactBuiltinConfigValue:
        if value is JsonNull.NULL:
            return None
        if type(value) is dict:
            return {key: decode_wire(item) for key, item in value.items()}
        if type(value) is list:
            return [decode_wire(item) for item in value]
        if isinstance(value, (dict, list)):
            raise ModelingError("ascend_config_rejected:0:TypeError:configuration values must have exact built-in types")
        return value

    result = resolve_vllm_ascend_config(
        decode_wire(raw), context,
        environment=AscendConfigEnvironment(
            VLLM_ASCEND_ENABLE_FLASHCOMM1=flashcomm_env,
            DYNAMIC_EPLB=_option_text(environment, "DYNAMIC_EPLB", "false"),
            EXPERT_MAP_RECORD=_option_text(environment, "EXPERT_MAP_RECORD", "false"),
        ),
        packages=PackageEvidence(
            cann_ops_transformer=providers.package_state("cann_ops_transformer"),
            vllm_omni=providers.package_state("vllm_omni"),
        ),
    )
    if isinstance(result, ConfigCapabilityGap):
        raise ModelingError(f"ascend_config_capability_gap:{result.stage}:{result.package}:{result.detail}")
    if isinstance(result, RejectedConfigError):
        reason = f"ascend_config_rejected:{result.stage}:{result.error_type}:{result.detail}"
        if result.detail == DCP_REJECTION_REASON:
            raise UnsupportedDcpError(reason)
        raise ModelingError(reason)
    return result


def _validate_kv_cache_dtype(raw_kv: JsonValue, hw: str) -> str:
    if is_wire_null(raw_kv):
        return ""
    norm = str(raw_kv).strip().lower()
    if not norm:
        return ""
    if norm not in _VALID_KV_DTYPE_TOKENS:
        raise ModelingError(f"kv_cache_dtype_invalid:{raw_kv!r}")
    norm = {"fp8": "fp8_e4m3", "c8": "int8"}.get(norm, norm)
    if hw in A2_A3_INT_ONLY_FAMILIES and norm in _A5_ONLY_KV_DTYPE_TOKENS:
        raise ModelingError(f"hw_isa_incompatible:{hw}:kv_cache_dtype={norm}:A2/A3_requires_bf16_or_c8")
    return norm


def _require_strict_spec_k(raw_k: JsonValue) -> int:
    if isinstance(raw_k, bool) or not isinstance(raw_k, int):
        raise ModelingError(f"ascend_fia_speculative_tokens_invalid:{raw_k!r}")
    if raw_k < 0:
        raise ModelingError(f"ascend_fia_speculative_tokens_negative:{raw_k}")
    if raw_k == 0:
        return 0
    return validate_fia_speculative_tokens(raw_k)


def _infer_structural_spec_method(model: ModelSpec) -> str:
    aux = model.auxiliary.value if model.auxiliary.present else None
    if aux is not None and aux.dspark.present:
        return "dspark"
    if aux is not None and aux.mtp.present:
        mtp = aux.mtp.value
        if (
            str(mtp.kind).lower() in {"dspark", "mtp_dspark", "dflash"}
            or mtp.noncausal_query_block
            or mtp.execution_mode == "block_dspark"
        ):
            return "dspark"
        if mtp.attention_kind == "mla":
            return "deepseek_mtp"
        if any(str(p.attention).lower() == "gdn" for p in model.layer_plans):
            return "qwen3_5_mtp"
        return "mtp"
    return "eagle3"


def _resolve_speculative_option(
    model: ModelSpec,
    *,
    hw: str,
    parallel: ParallelSpec,
    role_norm: str,
    requested_options: Mapping[str, JsonValue],
    effective_kv: str,
    dispositions: list[tuple[str, str, str]],
) -> tuple[Slot[SpeculativeSpec], str, int, bool]:
    """Resolve speculative spec strictly (K <= 15, zero clamping, zero 0.7 fabrication)."""
    del hw, parallel, effective_kv
    req_spec = requested_options.get("speculative")
    req_k_raw = requested_options.get("num_speculative_tokens", JsonNull.NULL)
    req_method = _option_text(requested_options, "spec_method").lower()
    req_enable = requested_options.get("enable_speculative")
    spec_cfg_in = requested_options.get("speculative_config")
    cfg_acceptance: Slot[tuple[float, ...]] = EMPTY_SLOT
    cfg_dist: Slot[tuple[float, ...]] = EMPTY_SLOT
    cfg_eager_draft = False
    if isinstance(spec_cfg_in, dict):
        if is_wire_null(req_k_raw) and "num_speculative_tokens" in spec_cfg_in:
            req_k_raw = spec_cfg_in["num_speculative_tokens"]
        if not req_method and _option_text(spec_cfg_in, "method"):
            req_method = _option_text(spec_cfg_in, "method").lower()
        if not is_wire_null(spec_cfg_in.get("acceptance", JsonNull.NULL)):
            cfg_acceptance = Slot.of(tuple(wire_number(x, "acceptance") for x in wire_array(spec_cfg_in["acceptance"], "acceptance")))
        if not is_wire_null(spec_cfg_in.get("accepted_distribution", JsonNull.NULL)):
            cfg_dist = Slot.of(tuple(wire_number(x, "accepted_distribution") for x in wire_array(spec_cfg_in["accepted_distribution"], "accepted_distribution")))
        if "enforce_eager_draft" in spec_cfg_in:
            cfg_eager_draft = _option_flag(spec_cfg_in, "enforce_eager_draft", False)

    declared: Slot[SpeculativeSpec] = EMPTY_SLOT
    if isinstance(req_spec, dict):
        declared = Slot.of(SpeculativeSpec.from_mapping(req_spec))
        raw_k = _require_strict_spec_k(declared.value.draft_len)
    elif not is_wire_null(req_k_raw):
        raw_k = _require_strict_spec_k(req_k_raw)
    elif req_enable is False:
        raw_k = 0
    elif req_enable is True:
        raise ModelingError("speculative_tokens_required_when_enabled")
    else:
        raw_k = 0

    if raw_k == 0:
        return EMPTY_SLOT, "", 0, False

    spec_method: str
    if req_method:
        if req_method in ASCEND_V2_REJECTED_SPECULATIVE_METHODS:
            raise ModelingError(f"unsupported_speculative_method_on_ascend_v2:{req_method}")
        if not is_supported_speculative_method(req_method):
            raise ModelingError(f"unsupported_speculative_method:{req_method}")
        spec_method = canonical_speculative_method(req_method)
    else:
        spec_method = _infer_structural_spec_method(model)

    is_hybrid = is_hybrid_recurrent_model(model)
    pd_matching_k = bool(
        is_hybrid
        or spec_method in NONCAUSAL_BLOCK_DRAFT_METHODS
    )
    eff_k = raw_k
    draft_eager = cfg_eager_draft
    if role_norm in _PD_ROLES:
        if pd_matching_k:
            dispositions.append(("pd_speculative_rule", "applied", f"pd_matching_k:K={eff_k}"))
        elif role_norm == "pd_prefill":
            eff_k = 1
            draft_eager = True
            dispositions.append(("pd_speculative_rule", "applied", f"pd_p1_dk:prefill_k=1:decode_k={raw_k}"))
        else:
            dispositions.append(("pd_speculative_rule", "applied", f"pd_p1_dk:decode_k={eff_k}"))

    if declared.present:
        measured = declared.value
        if measured.draft_len == eff_k:
            spec_obj = measured
        else:
            spec_obj = SpeculativeSpec(
                draft_len=eff_k,
                acceptance=measured.acceptance_marginals()[:eff_k],
                acceptance_mode="marginal",
                source=measured.source or f"vllm-ascend:{spec_method}",
                label=measured.label,
            )
    elif cfg_dist.present and len(cfg_dist.value) == eff_k + 1:
        spec_obj = SpeculativeSpec(
            draft_len=eff_k,
            accepted_distribution=cfg_dist,
            source=f"vllm-ascend:{spec_method}",
        )
    elif cfg_acceptance.present and len(cfg_acceptance.value) >= eff_k:
        spec_obj = SpeculativeSpec(
            draft_len=eff_k,
            acceptance=cfg_acceptance.value[:eff_k],
            acceptance_mode="marginal",
            source=f"vllm-ascend:{spec_method}",
        )
    elif not is_wire_null(requested_options.get("mtp_acceptance_length", JsonNull.NULL)):
        raw_accept = requested_options["mtp_acceptance_length"]
        if isinstance(raw_accept, bool) or not isinstance(raw_accept, (int, float)) or not math.isfinite(float(raw_accept)):
            raise ModelingError(f"invalid_mtp_acceptance_length:{raw_accept!r}")
        accept_val = float(raw_accept)
        if not (1.0 <= accept_val <= float(1 + raw_k)):
            raise ModelingError(f"invalid_mtp_acceptance_length:{raw_accept!r}")
        per_pos_prob = max(0.0, min(1.0, (accept_val - 1.0) / float(raw_k)))
        marginals = tuple(per_pos_prob for _ in range(eff_k))
        spec_obj = SpeculativeSpec(
            draft_len=eff_k,
            acceptance=marginals,
            acceptance_mode="marginal",
            source=f"vllm-ascend:{spec_method}",
            label="explicit_mtp_acceptance_length",
        )
    else:
        return EMPTY_SLOT, spec_method, eff_k, draft_eager
    return Slot.of(spec_obj), spec_method, eff_k, draft_eager


def _build_stream_overlap_policy(
    hardware: Hardware,
    model: ModelSpec,
    *,
    track: StackTrack,
    eff_mso: bool,
    has_comm: bool,
) -> StreamOverlapPolicy:
    """Build per-die stream lane budgets and event sync edges from hardware topology."""
    if not hardware.dies:
        raise ModelingError(f"stack_hardware_dies_required:{hardware.sku}")
    die = hardware.dies[0]
    total_aic = die.aic_count
    total_aiv = die.owner_count("vector")
    lanes: list[StreamLaneBudget] = []
    edges: list[StreamSyncEdge] = []
    joins: list[tuple[str, tuple[str, ...]]] = []
    overlaps: list[str] = []

    has_kda = any(str(p.attention).lower() == "kda" for p in model.layer_plans)
    if eff_mso:
        aux_aic = max(MIN_STREAM_CORES, total_aic // MSO_AUX_AIC_DIVISOR)
        aux_aiv = max(MIN_STREAM_CORES, total_aiv // MSO_AUX_AIV_DIVISOR)
        main_aic = max(MIN_STREAM_CORES, total_aic - aux_aic)
        main_aiv = max(MIN_STREAM_CORES, total_aiv - aux_aiv)
        lanes.append(StreamLaneBudget(
            stream_id="main", die_id=0, aic_budget=Slot.of(main_aic), aiv_budget=Slot.of(main_aiv),
            isolation="disjoint", priority=0,
        ))
        lanes.append(StreamLaneBudget(
            stream_id="shared_expert_mso", die_id=0, aic_budget=Slot.of(aux_aic), aiv_budget=Slot.of(aux_aiv),
            isolation="disjoint", priority=1,
        ))
        edges.append(StreamSyncEdge(
            event_id="ev.mso_fork", record_stream="main", record_after="moe_router",
            wait_stream="shared_expert_mso", wait_before=("shared_expert_gate_up",),
        ))
        edges.append(StreamSyncEdge(
            event_id="ev.mso_join", record_stream="shared_expert_mso", record_after="shared_expert_down",
            wait_stream="main", wait_before=("moe_residual_add",),
        ))
        joins.append(("moe_residual_add", ("routed_moe_combine", "shared_expert_down")))
        overlaps.append("shared_expert_mso")
    else:
        lanes.append(StreamLaneBudget(
            stream_id="main", die_id=0, aic_budget=Slot.of(total_aic), aiv_budget=Slot.of(total_aiv),
            isolation="shared_cap", priority=0,
        ))

    if has_kda and track != "eager":
        lanes.append(StreamLaneBudget(
            stream_id="kda_bfg_aux", die_id=0,
            aic_budget=Slot.of(max(MIN_STREAM_CORES, total_aic // MSO_AUX_AIC_DIVISOR)),
            aiv_budget=Slot.of(max(MIN_STREAM_CORES, total_aiv // MSO_AUX_AIV_DIVISOR)),
            isolation="shared_cap", priority=1,
        ))
        edges.append(StreamSyncEdge(
            event_id="ev.kda_bfg_join", record_stream="kda_bfg_aux", record_after="fused_bfg_proj",
            wait_stream="main", wait_before=("kda_recurrent_step",),
        ))
        overlaps.append("kda_bfg_dual_stream")

    if has_comm:
        lanes.append(StreamLaneBudget(
            stream_id="comm", die_id=0, aic_budget=Slot.of(0),
            aiv_budget=Slot.of(max(MIN_STREAM_CORES, total_aiv // MSO_AUX_AIV_DIVISOR)),
            isolation="shared_cap", priority=1,
        ))
        edges.append(StreamSyncEdge(
            event_id="ev.comm_done", record_stream="comm", record_after="collective_allreduce",
            wait_stream="main", wait_before=("post_comm_norm",),
        ))
        overlaps.append("comm_stream")

    return StreamOverlapPolicy(
        lanes=tuple(lanes),
        sync_edges=tuple(edges),
        joins=tuple(joins),
        service_terminal="token_commit",
        enabled_overlaps=tuple(overlaps),
    )


def _splitting_ops_for_model(model: ModelSpec) -> tuple[str, ...]:
    ops: list[str] = []
    attns = {str(p.attention).lower() for p in model.layer_plans} or {str(model.attention).lower()}
    if "mla" in attns:
        ops.append("vllm.unified_mla_attention_with_output")
    if attns - {"mla", "kda", "gdn"}:
        ops.append("vllm.unified_attention_with_output")
    if attns & {"kda", "gdn"}:
        ops.append("vllm.linear_attention")
    return tuple(ops)


def _build_piecewise_split_points(
    model: ModelSpec,
    capture_rule: Slot[CaptureBucketRule],
) -> tuple[PiecewiseSplitPoint, ...]:
    if not capture_rule.present or capture_rule.value.mode not in {"piecewise", "full_and_piecewise"}:
        return ()
    splits: list[PiecewiseSplitPoint] = []
    keys = capture_rule.value.piecewise_keys
    selected_key = Slot.of(keys[0]) if keys else EMPTY_SLOT
    for idx, plan in enumerate(model.layer_plans):
        n_id = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
        attn = str(plan.attention or model.attention).lower()
        splits.append(PiecewiseSplitPoint(
            call_or_occurrence_id=f"target.L{n_id}.{attn}_core",
            scope="target",
            stage=0,
            segment_index=idx,
            reason=f"piecewise_splitting_op:{attn}",
            selected_key=selected_key,
            host_launch_id=f"launch.seg.{idx}",
            eager_island=True,
        ))
    return tuple(splits)


def _build_stars_submit_policies(
    hardware: Hardware,
    capture_rule: Slot[CaptureBucketRule],
    stream_policy: Slot[StreamOverlapPolicy],
) -> tuple[StarsSubmitPolicy, ...]:
    """Use the bound dispatch envelope or explicitly declared STARS timings."""
    die = hardware.dies[0]
    datapath = datapath_for_die(die)
    table = active_stars_primitive_table()
    sku, cores = primitive_calibration_target(hardware)
    if not table.present:
        binding = bind_primitive_table(
            sku, mode="bundled", datapath=Slot.of(datapath), calibration_core_counts=cores,
        )
    else:
        if sku != hardware.sku and table.value.sku == hardware.sku:
            sku, cores = hardware.sku, EMPTY_SLOT
        binding = bind_loaded_primitive_table(sku, table.value, datapath, calibration_core_counts=cores)
    dispatch = binding.dispatch_envelope.value if binding.dispatch_envelope.present else None
    calibrated = table.present and table.value.provenance.calibrated
    launch_ns = die.launch_us * NS_PER_US
    stars = die.dispatch_sync.value.stars if die.dispatch_sync.present else None
    mode = capture_rule.value.mode if capture_rule.present else "none"
    replay: Literal["eager", "full_graph", "captured_segment"]
    if mode in {"full", "decode_only_graph_capture"}:
        replay = "full_graph"
    elif mode in {"piecewise", "full_and_piecewise"}:
        replay = "captured_segment"
    else:
        replay = "eager"
    fifo_lanes = stars.lanes if stars is not None else DEFAULT_STARS_FIFO_LANES
    queue_depth = stars.queue_depth if stars is not None else (
        dispatch.stars_queue_depth if dispatch is not None else DEFAULT_STARS_QUEUE_DEPTH
    )
    if dispatch is None and calibrated:
        raise ModelingError(f"stars_primitive_dispatch_missing:{hardware.sku}:P15_rts_stars")
    ns_per_ms = NS_PER_US * 1000
    if dispatch is None:
        cadence = first_issue = launch_ns
    else:
        cadence = dispatch.issue_interval_ms * ns_per_ms
        first_issue_ms = dispatch.host_submit_ms if replay == "eager" else dispatch.aiv_first_issue_ms
        first_issue = first_issue_ms * ns_per_ms
    if stars is not None and stars.issue_interval_us > 0:
        cadence = stars.issue_interval_us * NS_PER_US
    if stars is not None and stars.first_issue_us > 0:
        first_issue = stars.first_issue_us * NS_PER_US
    if cadence <= 0 or first_issue <= 0:
        if calibrated:
            raise ModelingError(f"stars_dispatch_timings_required:{hardware.sku}:P15_rts_stars:{replay}")
        cadence = cadence if cadence > 0 else launch_ns
        first_issue = first_issue if first_issue > 0 else launch_ns

    policies: list[StarsSubmitPolicy] = [
        StarsSubmitPolicy(
            controller_scope="die", die_id=0, stream_id="main", owner_kind="aic",
            fifo_lanes=fifo_lanes, queue_depth=queue_depth,
            issue_cadence_ns=cadence, first_issue_cost_ns=first_issue,
            predecessor_policy="stream_fifo", credit_release_on="kernel_complete",
            replay_mode=replay,
        ),
        StarsSubmitPolicy(
            controller_scope="die", die_id=0, stream_id="main", owner_kind="aiv",
            fifo_lanes=fifo_lanes, queue_depth=queue_depth,
            issue_cadence_ns=cadence, first_issue_cost_ns=first_issue,
            predecessor_policy="stream_fifo", credit_release_on="kernel_complete",
            replay_mode=replay,
        ),
    ]
    if stream_policy.present:
        for lane in stream_policy.value.lanes:
            if lane.stream_id == "main":
                continue
            owner: Literal["hccl", "mix"] = "hccl" if lane.stream_id == "comm" else "mix"
            policies.append(StarsSubmitPolicy(
                controller_scope="die", die_id=lane.die_id, stream_id=lane.stream_id,
                owner_kind=owner,
                fifo_lanes=fifo_lanes, queue_depth=queue_depth,
                issue_cadence_ns=cadence, first_issue_cost_ns=first_issue,
                predecessor_policy="explicit_deps", credit_release_on="kernel_complete",
                replay_mode=replay,
            ))
    return tuple(policies)


def _pd_local_tokens_for_abi(abi: CacheStateABI, transfer_tokens: int) -> int:
    tokens = max(1, int(transfer_tokens))
    eff_tokens = min(tokens, abi.window.value_or(tokens))
    if abi.draft_context_cap.present:
        eff_tokens = min(eff_tokens, abi.draft_context_cap.value)
    place = abi.placement
    if place.token_ownership_axis in {"dcp_head", "cp_striped"} and len(place.rank_ids) > 1:
        cp_shard = len(place.rank_ids)
        interleave = max(1, int(abi.cp_interleave_size or abi.kv_block_size or DEFAULT_KV_BLOCK_SIZE))
        full_cycles, rem = divmod(eff_tokens, cp_shard * interleave)
        return full_cycles * interleave + min(rem, interleave)
    return eff_tokens


def _pd_transfer_bytes_for_abi(abi: CacheStateABI, transfer_tokens: int) -> int:
    """Compute exact per-rank valid transfer bytes for one ``CacheStateABI`` over ``transfer_tokens``."""
    local_tokens = _pd_local_tokens_for_abi(abi, transfer_tokens)
    block = max(1, int(abi.kv_block_size or 1))
    total = 0
    for idx_pl, plane in enumerate(abi.planes):
        if plane.allocation_frequency in {"checkpoint", "layer"} or plane.plane_id == "replay_records":
            continue
        unit_bytes = plane.exact_bytes()
        if plane.allocation_frequency == "request_slot":
            if plane.plane_id == "index_tail" or abi.component_role == "compressor_state":
                cap_rows = max(1, int(plane.logical_shape[0])) if plane.logical_shape else 1
                live_rows = min(local_tokens, cap_rows)
                total += (unit_bytes * live_rows) // cap_rows
            elif abi.component_role == "recurrent_state" and abi.rollback_slots > 0:
                if idx_pl == 0 or plane.plane_id == "recurrent_state":
                    if abi.checkpoint_slots > 0:
                        total += unit_bytes
                    else:
                        total += unit_bytes // (1 + int(abi.rollback_slots))
                elif abi.history_slots > 0:
                    total += (unit_bytes * int(abi.history_slots)) // (int(abi.history_slots) + int(abi.rollback_slots))
                else:
                    total += unit_bytes
            else:
                total += unit_bytes
        elif plane.allocation_frequency in {"token", "token_group"}:
            rows = (
                abi.compressed_append_units(0, local_tokens)
                if (abi.compression_ratio > 1 or abi.pooling_ratio > 1)
                else local_tokens
            )
            total += rows * unit_bytes
        else:
            full_pages, rem_tok = divmod(local_tokens, block)
            plane_bytes = full_pages * unit_bytes
            if rem_tok > 0:
                if "block_group" in plane.logical_axes:
                    g_ext = int(plane.group_extents[0]) if plane.group_extents else MXFP_GROUP_SIZE
                    groups = (rem_tok + max(1, g_ext) - 1) // max(1, g_ext)
                    other = math.prod(d for ax, d in zip(plane.logical_axes, plane.logical_shape, strict=True) if ax != "block_group")
                    tail_b = int(round(other * groups * dtype_bytes(plane.dtype) / max(1, plane.packed_elements)))
                elif "token" in plane.logical_axes:
                    other = math.prod(d for ax, d in zip(plane.logical_axes, plane.logical_shape, strict=True) if ax != "token")
                    tail_b = int(round(other * rem_tok * dtype_bytes(plane.dtype) / max(1, plane.packed_elements)))
                else:
                    tail_b = (unit_bytes * rem_tok + block - 1) // block
                plane_bytes += min(unit_bytes, tail_b)
            total += plane_bytes
    return total


def _partial_page_requires_repack(abi: CacheStateABI, local_tokens: int) -> bool:
    block = max(1, int(abi.kv_block_size or 1))
    if local_tokens % block == 0:
        return False
    for plane in abi.planes:
        if plane.allocation_frequency != "page" or "token" not in plane.logical_axes:
            continue
        prefix_size = sum(1 for _ in takewhile(lambda axis: axis != "token", plane.logical_axes))
        if any(dim > 1 for dim in plane.physical_shape[:prefix_size]):
            return True
    return False


def _parse_c8_downgraded_layers(dispositions: Sequence[tuple[str, str, str]]) -> tuple[bool, set[tuple[str, int]]]:
    all_layers = False
    layers: set[tuple[str, int]] = set()
    for name, status, detail in dispositions:
        if name != "kv_cache_c8_producer" or status != "downgraded":
            continue
        if "layer=" not in detail:
            all_layers = True
            continue
        scope = "target"
        layer_id: Slot[int] = EMPTY_SLOT
        for part in detail.split(":"):
            if part.startswith("scope="):
                scope = part.split("=", 1)[1].strip()
            elif part.startswith("layer="):
                layer_id = Slot.of(int(part.split("=", 1)[1].strip()))
        if layer_id.present:
            layers.add((scope, layer_id.value))
    return all_layers, layers


def _build_pd_kv_transfer_spec(
    quant_plan: RuntimeQuantPlan,
    *,
    hw: str,
    mode_str: str,
    transport_str: str,
    role_norm: str = "colocated",
    transfer_tokens: int = 1,
) -> PdKvTransferSpec:
    """Validate PdTransferMode and PdTransportKind strictly with zero coercion."""
    if mode_str not in PD_TRANSFER_MODES:
        raise ModelingError(f"pd_transfer_mode_invalid:{mode_str!r}")
    if transport_str not in PD_TRANSPORT_KINDS:
        raise ModelingError(f"pd_transfer_transport_invalid:{transport_str!r}")
    mode = stack_label(mode_str, PD_TRANSFER_MODES, "pd_transfer_mode")
    transport = stack_label(transport_str, PD_TRANSPORT_KINDS, "pd_transport")
    c8_all_layers, c8_layers = _parse_c8_downgraded_layers(quant_plan.dispositions)
    conv_recipe = ""
    any_conversion = False
    edges: list[PdLayerTransferEdge] = []
    for abi in (*quant_plan.kv_cache_abi, *quant_plan.index_cache_abi, *quant_plan.recurrent_state_abi):
        if abi.scope not in {"target", "draft"} or abi.component_role == "engram_table":
            continue
        local_tokens = _pd_local_tokens_for_abi(abi, transfer_tokens)
        n_bytes = _pd_transfer_bytes_for_abi(abi, transfer_tokens)
        is_c8_mismatch = (
            abi.component_role == "kv_combined"
            and (
                abi.recipe_abi_id in {"gqa_int8", "gqa_faquant"}
                or (role_norm == "pd_prefill" and (c8_all_layers or (abi.scope, abi.native_layer) in c8_layers))
            )
        )
        edge_repack = is_c8_mismatch
        edge_recipe = ""
        if is_c8_mismatch:
            src_dt = abi.planes[0].dtype if (role_norm == "pd_prefill" and abi.planes[0].dtype in {"bf16", "fp16"}) else "bf16"
            edge_recipe = f"kv_c8_{src_dt}_to_int8_quantize"
            any_conversion = True
            conv_recipe = conv_recipe or edge_recipe
        elif _partial_page_requires_repack(abi, local_tokens):
            edge_repack = True
            edge_recipe = "kv_partial_page_gather_pack"
        edges.append(PdLayerTransferEdge(
            native_layer=abi.native_layer,
            source_ready_event=f"ev.prefill_ready.{abi.producer_key}",
            dest_ready_event=f"ev.decode_ready.{abi.producer_key}",
            source_abi_key=abi.producer_key,
            dest_abi_key=abi.producer_key,
            byte_range=(0, n_bytes),
            requires_repack=edge_repack,
            repack_recipe_id=edge_recipe,
        ))
    route = "ub_direct" if hw == "a5" else ("hccs_sw" if hw == "a3" else "roce")
    return PdKvTransferSpec(
        mode=mode,
        transport=transport,
        source_pool_id="prefill",
        dest_pool_id="decode",
        layer_edges=tuple(edges),
        route=route,
        receive_credits=DEFAULT_PD_RECEIVE_CREDITS,
        conversion_required=any_conversion,
        conversion_recipe_id=conv_recipe if any_conversion else "",
        last_reader_event="ev.decode_kv_consume_done",
    )


def _mla_quant_facts(
    model: ModelSpec, quant_plan: RuntimeQuantPlan, mla_layer_id: int,
) -> tuple[str, str, bool, bool, bool, bool]:
    port_map = {coord: abi for coord, abi in quant_plan.port_abis}
    qa_abi = port_map.get(("target", mla_layer_id, "mla.q_a_proj"))
    if qa_abi is not None:
        act_dtype = (qa_abi.output_dtype or qa_abi.input_dtype).lower()
        weight_quant = qa_abi.linear_method.lower()
        if weight_quant == "w8a8" and qa_abi.weight_quant.dynamic_act.value_or(True):
            weight_quant = "w8a8_dynamic"
        if weight_quant == "mx_fp8":
            weight_quant = "mxfp8"
        if weight_quant == "dense":
            weight_quant = str(qa_abi.weight_dtype or act_dtype).lower()
        is_w4a8 = qa_abi.linear_method == "w4a8"
    else:
        act_dtype = model.activation_dtype.lower()
        weight_quant = (model.weight_dtype or act_dtype).lower()
        is_w4a8 = weight_quant == "int4"

    is_int8_kv = False
    has_kv_scale = False
    is_non_bf16_kv = False
    for kv_abi in quant_plan.kv_cache_abi:
        if kv_abi.native_layer == mla_layer_id:
            if kv_abi.planes:
                kv_dt = str(kv_abi.planes[0].dtype).lower()
                is_int8_kv = kv_dt == "int8"
                is_non_bf16_kv = kv_dt not in {"bf16", "bfloat16"}
            has_kv_scale = any(p.plane_kind == "scale" for p in kv_abi.planes)
            break
    return act_dtype, weight_quant, is_w4a8, is_int8_kv, has_kv_scale, is_non_bf16_kv


def _index_cache_dtypes(quant_plan: RuntimeQuantPlan) -> frozenset[tuple[str, str]]:
    """Return the target's unpooled index-cache payload and scale tuples."""
    formats: set[tuple[str, str]] = set()
    for idx_abi in quant_plan.index_cache_abi:
        if idx_abi.scope != "target" or idx_abi.pooling_ratio > 1:
            continue
        payload_dt = ""
        scale_dt = ""
        for plane in idx_abi.planes:
            if plane.plane_kind == "payload" and not payload_dt:
                payload_dt = str(plane.dtype).strip().lower()
            elif plane.plane_kind == "scale" and not scale_dt:
                scale_dt = str(plane.dtype).strip().lower()
        if payload_dt:
            formats.add((payload_dt, scale_dt))
    return frozenset(formats)


def _bf16_indexer_abi(
    layers: Sequence[LayerPlan], *, hw: str, query_dtype: str, weight_dtype: str, cp: int,
) -> Slot[str]:
    """Check caller geometry. The operator owns workspace and tiling admission."""
    if query_dtype not in {"bf16", "bfloat16"} or cp != 1:
        return EMPTY_SLOT
    if any(p.candidate_filter or p.index_dim != 128 or not 1 <= p.index_heads <= 64 for p in layers):
        return EMPTY_SLOT
    if any(p.compress_ratio > 1 for p in layers):
        return Slot.of("v2")
    if any(not 1 <= p.index_topk <= 8192 or (p.index_topk > 2048 and p.index_topk % 1024) for p in layers):
        return EMPTY_SLOT
    allowed_weights = {"", "bf16", "bfloat16"}
    if hw in A2_A3_INT_ONLY_FAMILIES and weight_dtype in allowed_weights | {"fp32", "float32"}:
        return Slot.of("v1")
    if hw == "a5" and weight_dtype in allowed_weights and all(p.index_heads in {8, 16, 24, 32, 64} for p in layers):
        return Slot.of("v1")
    return EMPTY_SLOT


_INT8_PROLOG_QUANTS = frozenset({"int8", "w8a8_int8", "w8a8_dynamic"})
_FP8_PROLOG_QUANTS = frozenset({"mxfp8", "fp8_e4m3", "fp8_e4m3fn"})
_SYNTHETIC_MXFP_PRESETS = frozenset({"w4a8_mxfp", "mxfp8_mxfp4"})


def _mla_preprocess_mode(
    plan: LayerPlan, *, hw: str, phase: str, num_tokens: int, pcp: int,
    eff_opts: Mapping[str, JsonValue], sparse: bool, strided: bool,
    act_dtype: str, weight_quant: str, is_w4a8: bool, is_int8_kv: bool, has_kv_scale: bool,
    input_size: int, registry: _MlaPrologSupport,
) -> str:
    """Select the source MLA caller against the stack's sealed ABI catalog."""
    if (plan.qk_rope_head_dim <= 0 or plan.q_lora_rank <= 0 or plan.kv_lora_rank <= 0
            or plan.mla_qkv_a_gate_fused
            or is_w4a8
            or act_dtype not in {"bf16", "bfloat16"}):
        return "native_decomposed"
    enable_mlapo = bool(eff_opts.get("mlapo", False))
    fa_quant = is_int8_kv and has_kv_scale
    if sparse:
        if is_int8_kv and not has_kv_scale:
            return "native_decomposed"
        is_consumer = eff_opts.get("role") == "pd_decode"
        prolog = (
            (hw != "A3" or (plan.mla_do_rope and not (eff_opts.get("enable_npugraph_ex") or eff_opts.get("enable_super_kernel")))) and weight_quant in _INT8_PROLOG_QUANTS if is_int8_kv
            else weight_quant in (_INT8_PROLOG_QUANTS | _FP8_PROLOG_QUANTS)
        )
        prolog |= weight_quant in {"bf16", "bfloat16"} and is_consumer and not is_int8_kv
        prolog &= plan.mla_do_rope or pcp <= 1
        # The sparse static path calls csrc/mla_preprocess, not the dense
        # cann_ops_transformer prolog. build_aclnn.sh omits it for Ascend950.
        mlapo = (
            hw == "A3" and plan.mla_do_rope and plan.qk_rope_head_dim == 64
            and weight_quant == "w8a8" and enable_mlapo and not is_int8_kv
        )
    else:
        prolog = strided and not fa_quant and pcp <= 1
        mlapo = (fa_quant or enable_mlapo) and not strided and pcp <= 1 and phase in {"decode", "draft"}
    if prolog and registry.supports_mla_prolog_v3(
        hw, weight_quant, input_size=input_size, q_rank=plan.q_lora_rank,
        kv_rank=plan.kv_lora_rank, rope_dim=plan.qk_rope_head_dim, nope_dim=plan.qk_nope_head_dim,
    ):
        return "prolog_v3" if plan.mla_do_rope else "prolog_v3_learned_rope_tail"
    return "mlapo" if mlapo and 0 < num_tokens <= 1024 else "native_decomposed"


def _mla_prolog_v3_options(
    model: ModelSpec,
    *,
    hw: str,
    parallel: ParallelSpec,
    is_int8_kv: bool,
    is_sparse_sfa: bool,
    mla_mode: str,
) -> Slot[StackPairs]:
    """Validate ``ascend_mla_prolog_v3`` domain and emit canonical binding options."""
    mla_layers = [p for p in model.layer_plans if str(p.attention).lower() == "mla"]
    if not mla_layers or parallel.cp < 1 or parallel.pcp < 1:
        return EMPTY_SLOT
    if str(model.activation_dtype or "").strip().lower() != "bf16":
        return EMPTY_SLOT
    quant = model.quant.value if model.quant.present else None
    if quant is None:
        return Slot.of((("preprocess_mode", mla_mode),))
    cache_dtypes = {"bf16", "fp8_e4m3"}
    categories = ("mla.q_a", "mla.q_b", "mla.kv_a")
    cache_dtype = quant.kv_dtype.strip().lower()
    packed = (
        hw in {"a3", "a5"} and is_int8_kv and cache_dtype == "int8"
        or hw == "a5" and is_sparse_sfa and cache_dtype == "fp8_e4m3"
        and mla_mode == "prolog_v3_learned_rope_tail"
    )
    for plan in mla_layers:
        pquant = projection_quant(quant, plan)
        w_ports = tuple(pquant.format_for(category) for category in categories)
        act_ports = tuple(compute_dtype_for(pquant, category)[1] for category in categories)
        proj_w, proj_act = w_ports[0], act_ports[0]
        layer_kv_dtype = str(pquant.kv_dtype or "").strip().lower()
        layer_is_draft = plan.scope in {"draft", "mtp", "dspark", "standalone_draft"}
        layer_packed = packed and not (layer_is_draft and layer_kv_dtype in cache_dtypes)
        if (
            len(set(w_ports)) != 1
            or len(set(act_ports)) != 1
            or proj_w not in {"bf16", "int8", "fp8_e4m3"}
            or (layer_packed and layer_kv_dtype != cache_dtype)
            or (not layer_packed and layer_kv_dtype not in cache_dtypes)
            or plan.mla_variant != "latent_mla"
            or plan.cache_kind != "dense"
            or int(plan.qk_rope_head_dim or 0) <= 0
            or (plan.q_lora_rank and plan.q_lora_rank not in {1536, 2048})
        ):
            return EMPTY_SLOT
        if layer_packed:
            if proj_w != layer_kv_dtype or proj_w not in {"int8", "fp8_e4m3"} or proj_act != proj_w:
                return EMPTY_SLOT
            if (plan.kv_lora_rank, plan.qk_rope_head_dim) != (512, 64):
                return EMPTY_SLOT
        declared_categories = dict(pquant.category_overrides).keys() | set(pquant.exclusions)
        indexer_category = "indexer_fp8" if "indexer_fp8" in declared_categories and "indexer.wq" not in declared_categories else "indexer.wq"
        if (
            mla_mode != "mlapo"
            and proj_act != model.activation_dtype
            and (plan.indexer or plan.owns_topk or plan.index_query_per_layer)
            and compute_dtype_for(pquant, indexer_category)[1] != proj_act
        ):
            return EMPTY_SLOT
    options: StackPairs = (("preprocess_mode", mla_mode),)
    if packed:
        options = (*options, ("cache_layout", "packed_int8_bf16_rope_fp32_scale"))
    return Slot.of(options)


def _select_mla_prolog_binding(
    model: ModelSpec,
    *,
    hw: str,
    hw_upper: str,
    phase: str,
    parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan,
    eff_opts: Mapping[str, JsonValue],
    registry: ProbedAbiRegistry,
) -> Slot[RecipeLoweringBinding]:
    """Resolve M1 MLA prolog / MLAPO recipe binding grounded in ``ProbedAbiRegistry``."""
    mla_plan = next((p for p in model.layer_plans if str(p.attention).lower() == "mla"), None)
    if mla_plan is None:
        return EMPTY_SLOT
    mla_nid = mla_plan.native_layer_id if mla_plan.native_layer_id >= 0 else mla_plan.index
    act_dtype, weight_quant, is_w4a8, is_int8_kv, has_kv_scale, is_non_bf16_kv = _mla_quant_facts(
        model, quant_plan, mla_nid,
    )
    has_faquant = any(
        w.allocation_id.startswith("faquant.") for w in quant_plan.prepared_weights
    )
    eff_seqs = max(1, _option_int(eff_opts, "max_num_seqs", 1))
    eff_spec_k = max(0, _option_int(eff_opts, "speculative_k", 0))
    est_tokens = eff_seqs * (1 + eff_spec_k)
    max_batched = _option_int(eff_opts, "max_num_batched_tokens", 0)
    if max_batched > 0:
        est_tokens = min(est_tokens, max_batched)
    is_sparse_sfa = bool(mla_plan.indexer)
    eff_has_kv_scale = has_kv_scale if is_sparse_sfa else (is_int8_kv and has_faquant)
    req_strided = eff_opts.get("is_strided_kv_cache")
    is_strided = (
        bool(req_strided)
        if req_strided is not None
        else bool(mla_plan.cache_kind == "dense" and not (is_int8_kv and eff_has_kv_scale))
    )
    mla_mode = _mla_preprocess_mode(
        mla_plan, hw=hw_upper, phase=phase, num_tokens=max(1, est_tokens), pcp=parallel.pcp,
        eff_opts=eff_opts, sparse=is_sparse_sfa, strided=is_strided, act_dtype=act_dtype,
        weight_quant=weight_quant, is_w4a8=is_w4a8, is_int8_kv=is_int8_kv,
        has_kv_scale=eff_has_kv_scale, input_size=model.hidden_size, registry=registry,
    )
    if mla_mode in {"prolog_v3", "prolog_v3_learned_rope_tail"} or (mla_mode == "mlapo" and not is_non_bf16_kv):
        v3_opts = _mla_prolog_v3_options(
            model, hw=hw, parallel=parallel, is_int8_kv=is_int8_kv, is_sparse_sfa=is_sparse_sfa, mla_mode=mla_mode,
        )
        if not v3_opts.present:
            return EMPTY_SLOT
        return Slot.of(RecipeLoweringBinding(selector="mla_prolog", recipe_id="ascend_mla_prolog_v3", options=v3_opts.value))
    return EMPTY_SLOT


def _kda_recurrent_domain_ok(
    kda_layers: Sequence[LayerPlan], model: ModelSpec, parallel: ParallelSpec,
) -> bool:
    """Match ``family_kda_recurrent.validate`` & ``kda_recurrent.Params`` operand domains."""
    if str(model.activation_dtype or "").strip().lower() != "bf16":
        return False
    tp = max(1, int(parallel.tp or 1))
    for plan in kda_layers:
        total_v = int(plan.linear_value_heads or plan.linear_heads or 0)
        total_k = int(plan.linear_key_heads or plan.linear_heads or 0)
        dk = int(plan.linear_key_head_dim or plan.linear_head_dim or 0)
        dv = int(plan.linear_head_dim or 0)
        local_v = math.ceil(total_v / tp) if total_v > 0 else 0
        local_k = math.ceil(total_k / tp) if total_k > 0 else 0
        state_dtype = str(plan.recurrent_state_dtype or "").strip().lower()
        if (
            dk != _KDA_NATIVE_KEY_WIDTH
            or dv not in _KDA_NATIVE_VALUE_WIDTHS
            or not (1 <= local_k <= local_v <= _KDA_NATIVE_MAX_VALUE_HEADS)
            or local_v % local_k != 0
            or state_dtype not in _KDA_NATIVE_STATE_DTYPES
        ):
            return False
    return True


def _kda_recurrent_options(plan: LayerPlan, activation: str) -> StackPairs:
    bound = plan.kda_gate_lower_bound.value if plan.kda_gate_lower_bound.present else None
    if bound is not None and not -5.0 <= bound < 0.0:
        return ()
    return (
        ("allow_neg_eigval", False), ("beta_dtype", activation), ("gate_dtype", activation),
        ("has_a_log", True), ("has_dt_bias", True), ("safe_gate", bound is not None),
        ("use_beta_sigmoid", True), ("output_writeback", plan.kda_output_writeback),
    )


def _kda_projection_signature(quant: QuantSpec, category: str) -> tuple[str | int | float | tuple[int, ...], ...]:
    role_quant = quant.for_category(category)
    abi = precision_abi_for_gemm(role_quant, category)
    base = (abi.linear_method, abi.input_dtype, abi.weight_dtype, abi.output_dtype, abi.compute_dtype, abi.accum_dtype)
    if abi.linear_method == "dense":
        return base
    return (*base,
        abi.weight_layout, abi.weight_block, role_quant.weight_block, role_quant.expert_block,
        abi.weight_scale_dtype, role_quant.execution_weight_scale_bytes() or role_quant.scale_bytes,
        role_quant.execution_int8_weight_metadata(), abi.act_group_size, abi.act_scale_dtype, abi.act_scale_pack,
    )


def _kda_projection_quant(quant: QuantSpec) -> QuantSpec:
    overrides = dict(quant.category_overrides)
    if "kda.f" in overrides or "kda.f" in quant.exclusions:
        return quant
    if any(quant.for_category(role).format_for(role) != "bf16" for role in ("kda.f_a", "kda.f_b")):
        return quant
    if "kda.f_a" in overrides:
        overrides["kda.f"] = overrides["kda.f_a"]
    return replace(quant, exclusions=(*quant.exclusions, "kda.f"), category_overrides=tuple(overrides.items()))


_paired_sfa_execution: Callable[[ModelSpec], JsonObject] = _catalog_paired_sfa_execution


def _select_kda_bindings(
    model: ModelSpec,
    *,
    hw: str,
    parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan,
    scoped_projections: bool = False,
) -> tuple[RecipeLoweringBinding, ...]:
    """Resolve KDA recurrent and mixed-projection bindings strictly within declared domains."""
    kda_layers = [p for p in model.layer_plans if str(p.attention).lower() == "kda"]
    if not kda_layers:
        return ()
    if any(plan.gate_rank > 0 and not plan.kda_beta_in_kernel for plan in kda_layers):
        raise ModelingError("kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate")

    bindings: list[RecipeLoweringBinding] = []
    if (
        parallel.pcp >= 1
        and (
            parallel.cp == 1
            or _paired_sfa_execution(model).get("recurrent_context_sharded") is False
        )
        and _kda_recurrent_domain_ok(kda_layers, model, parallel)
    ):
        rec_id = (
            "ascend_recurrent_kda_arch35"
            if hw == "a5" else "ascend_recurrent_kda_arch22"
        )
        kda_opts: StackPairs = ()
        if hw == "a5" or (hw == "a3" and all(p.kda_beta_in_kernel for p in kda_layers)):
            options = [_kda_recurrent_options(p, model.activation_dtype) for p in kda_layers]
            if all(item == options[0] for item in options):
                kda_opts = options[0]
        bindings.append(RecipeLoweringBinding(
            selector="kda",
            recipe_id=rec_id,
            options=kda_opts,
            phase=Slot.of('decode'),
            max_query_tokens=Slot.of(_KDA_DECODE_MAX_QUERY_TOKENS),
        ))

    quant = model.quant.value if model.quant.present else None
    if not scoped_projections and quant is not None and str(model.activation_dtype or "").strip().lower() == "bf16":
        tp = max(1, int(parallel.tp or 1))
        port_map = {
            (lid, role): abi
            for (sc, lid, role), abi in quant_plan.port_abis
            if sc == "target"
        }
        mixed_ok = True
        for plan in kda_layers:
            heads = plan.linear_value_heads or plan.linear_heads
            keys = plan.linear_key_heads or plan.linear_heads
            dk = plan.linear_key_head_dim or plan.linear_head_dim
            if (
                heads != keys
                or heads % tp != 0
                or plan.gate_rank
                or dk != plan.linear_head_dim
            ):
                mixed_ok = False
                break
            pquant = _kda_projection_quant(projection_quant(quant, plan))
            qkv_reps = {_kda_projection_signature(pquant, f"kda.{role}") for role in ("q", "k", "v")}
            bfg_reps = {_kda_projection_signature(pquant, f"kda.{role}") for role in ("b", "f", "g")}
            if (
                len(qkv_reps) != 1
                or compute_dtype_for(pquant, "kda.q")[1] == model.activation_dtype
                or len(bfg_reps) != 1
                or any(
                    pquant.for_category(f"kda.{role}").format_for(f"kda.{role}") != "bf16"
                    for role in ("b", "f_a", "f_b", "f", "g")
                )
            ):
                mixed_ok = False
                break
            nid = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
            kda_qkv_abis = [
                port_map[(nid, role)]
                for role in _KDA_QKV_PORT_ROLES
                if (nid, role) in port_map
            ]
            if kda_qkv_abis and any(
                abi.linear_method == "dense"
                or str(abi.input_dtype or "").strip().lower() in {"", "bf16", "fp16", "fp32"}
                for abi in kda_qkv_abis
            ):
                mixed_ok = False
                break
            kda_bfg_abis = [
                port_map[(nid, role)]
                for role in _KDA_BFG_PORT_ROLES
                if (nid, role) in port_map
            ]
            if any(
                abi.linear_method != "dense"
                or str(abi.weight_dtype or "").strip().lower() not in {"", "bf16"}
                or str(abi.input_dtype or "").strip().lower() not in {"", "bf16"}
                for abi in kda_bfg_abis
            ):
                mixed_ok = False
                break
        if mixed_ok:
            bindings.append(RecipeLoweringBinding(
                selector="kda_input_projection",
                recipe_id="ascend_kda_mixed_projection",
            ))
    return tuple(bindings)


def _select_gdn_bindings(
    model: ModelSpec,
    *,
    hw: str,
    parallel: ParallelSpec,
    excluded: frozenset[str],
) -> tuple[RecipeLoweringBinding, ...]:
    """Resolve GDN decode and A5 prefill bindings strictly within declared kernel domains."""
    gdn_layers = [p for p in model.layer_plans if str(p.attention).lower() == "gdn"]
    if not gdn_layers or parallel.pcp != 1:
        return ()
    act_dtype = str(model.activation_dtype or "").strip().lower()
    if act_dtype != "bf16":
        return ()
    tp = max(1, int(parallel.tp or 1))
    decode_ok = True
    prefill_ok = hw == "a5"
    for plan in gdn_layers:
        state_dtype = str(plan.recurrent_state_dtype or "").strip().lower()
        conv_dtype = str(plan.conv_state_dtype or "").strip().lower()
        if state_dtype != "fp32" or conv_dtype != act_dtype:
            decode_ok = False
            prefill_ok = False
            break
        total_keys = plan.linear_key_heads or plan.linear_heads
        total_values = plan.linear_value_heads or plan.linear_heads
        dk = plan.linear_key_head_dim or plan.linear_head_dim
        keys = math.ceil(total_keys / tp)
        values = math.ceil(total_values / tp)
        if not keys or (tp > total_keys and (tp % total_keys or (2 * total_keys * dk) % tp)) or values % keys:
            decode_ok = prefill_ok = False
            break
        prefill_ok &= gdn_chunk64_supported(keys, values, dk, plan.linear_head_dim)
    bindings: list[RecipeLoweringBinding] = []
    if decode_ok:
        native_decode = hw == "a5" and "recurrent_decode_native_kernels" not in excluded
        gdn_opts: StackPairs = (
            (("recurrent_implementation", "arch35_fp32"),) if native_decode else ()
        )
        bindings.append(RecipeLoweringBinding(
            selector="gdn_decode",
            recipe_id="ascend_gdn_decode",
            options=gdn_opts,
            phase=Slot.of('decode'),
            min_query_tokens=Slot.of(1),
            max_query_tokens=Slot.of(1),
        ))
        bindings.append(RecipeLoweringBinding(
            selector="gdn_decode",
            recipe_id="ascend_gdn_decode",
            options=gdn_opts,
            phase=Slot.of('decode'),
            min_query_tokens=Slot.of(_GDN_SPECULATIVE_MIN_QUERY_TOKENS),
            max_query_tokens=(Slot.of(_GDN_A5_MAX_QUERY_TOKENS) if native_decode else Slot()),
        ))
    if prefill_ok and "gdn_chunk64_prefill" not in excluded:
        bindings.append(RecipeLoweringBinding(selector="gdn_prefill", recipe_id="gdn_prefill_arch35"))
    return tuple(bindings)


def _select_indexer_binding(
    model: ModelSpec,
    *,
    hw: str,
    parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan,
    eff_opts: Mapping[str, JsonValue],
) -> Slot[RecipeLoweringBinding]:
    """Resolve INT8/FP8/BF16 LightningIndexerV2 binding strictly within declared operator domains."""
    idx_plans = [p for p in model.layer_plans if p.indexer and int(p.index_kpool or 1) == 1]
    if not idx_plans:
        return EMPTY_SLOT
    index_formats = _index_cache_dtypes(quant_plan)
    if len(index_formats) > 1:
        # A global binding can't represent several index-cache ABIs.
        return EMPTY_SLOT
    abi_idx_dtype, abi_idx_scale = next(iter(index_formats), ("", ""))
    q_idx = model.quant.value if model.quant.present else None
    model_idx_dtype = q_idx.index_dtype.strip().lower() if q_idx is not None else ""
    model_idx_scale = q_idx.index_scale_dtype.strip().lower() if q_idx is not None else ""
    idx_dtype = abi_idx_dtype or model_idx_dtype
    idx_scale = abi_idx_scale or model_idx_scale
    if (
        idx_dtype == "int8"
        and idx_scale == "fp16"
        and (not model_idx_dtype or model_idx_dtype == "int8")
        and (not model_idx_scale or model_idx_scale == "fp16")
        and int(parallel.cp or 1) == 1
        and is_shipping_abi_available(SHARDED_QUANT_INDEXER_ABI, hw.upper())
        and all(
            not p.candidate_filter
            and int(p.index_dim or 0) == _QLI_NATIVE_HEAD_DIM
            and int(p.index_heads or 0) == _QLI_NATIVE_HEADS
            and 1 <= int(p.index_topk or 0) <= _QLI_NATIVE_TOPK_MAX
            and 1 <= p.compress_ratio <= _QLI_NATIVE_COMPRESS_MAX
            and (p.compress_ratio & (p.compress_ratio - 1)) == 0
            for p in idx_plans
        )
    ):
        return Slot.of(RecipeLoweringBinding(
            selector="quant_lightning_indexer",
            recipe_id="cann_quant_lightning_indexer_v2_complete",
        ))
    if (
        hw == "a5"
        and idx_dtype == "fp8_e4m3"
        and idx_scale == "fp32"
        and (not model_idx_dtype or model_idx_dtype == "fp8_e4m3")
        and (not model_idx_scale or model_idx_scale == "fp32")
        and int(parallel.cp or 1) == 1
        and int(parallel.pcp or 1) >= 1
        and all(
            not p.candidate_filter
            and int(p.index_dim or 0) == _QLI_NATIVE_HEAD_DIM
            and int(p.index_heads or 0) in _QLI_ARCH35_HEAD_COUNTS
            and 1 <= int(p.index_topk or 0) <= _QLI_NATIVE_TOPK_MAX
            and 1 <= p.compress_ratio <= _QLI_NATIVE_COMPRESS_MAX
            and (p.compress_ratio & (p.compress_ratio - 1)) == 0
            for p in idx_plans
        )
    ):
        return Slot.of(RecipeLoweringBinding(
            selector="quant_lightning_indexer",
            recipe_id="cann_quant_lightning_indexer_v2_complete",
        ))
    if idx_dtype in {"bf16", "bfloat16"}:
        weight_dtype = compute_dtype_for(q_idx, "indexer.weights")[1] if q_idx is not None else model.activation_dtype
        abi = _bf16_indexer_abi(
            idx_plans, hw=hw, query_dtype=model.activation_dtype, weight_dtype=weight_dtype, cp=parallel.cp,
        )
        unpooled_abis = tuple(
            abi for abi in quant_plan.index_cache_abi
            if abi.scope == "target" and int(abi.pooling_ratio or 1) == 1
        )
        if abi.present and abi.value == "v1":
            idx_kblock = _option_int(eff_opts, "index_kernel_block_size", VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE)
            if unpooled_abis:
                for idx_abi in unpooled_abis:
                    validate_index_cache_page_geometry(
                        idx_abi.kv_block_size,
                        idx_abi.effective_kernel_block_size,
                        require_v1_bounds=True,
                    )
                idx_kblock = unpooled_abis[0].effective_kernel_block_size
            else:
                mgr_blk = _option_int(eff_opts, "kv_block_size", DEFAULT_KV_BLOCK_SIZE)
                validate_index_cache_page_geometry(mgr_blk, idx_kblock, require_v1_bounds=True)
            return Slot.of(RecipeLoweringBinding(
                selector="lightning_indexer",
                recipe_id="sparse_indexer",
                options=(("abi", "aclnnLightningIndexer"), ("kernel_block_size", idx_kblock)),
            ))
        if abi.present and abi.value == "v2":
            return Slot.of(RecipeLoweringBinding(
                selector="lightning_indexer", recipe_id="cann_bf16_lightning_indexer_v2_complete",
            ))
    return EMPTY_SLOT


_SPARSE_KV_OPTION_DEFAULTS: JsonObject = {
    "dram_size_per_dp_gb": 128.0, "topk_buffer_size": 2048, "miss_rate": 0.15,
    "use_fused_copy_sfa": True, "use_fused_overlap": False, "keep_device_kv_cache": False,
    "store_index_k_on_host": False, "layerwise_kv_offload": False, "num_shared_layers": 2,
    "soc_family": JsonNull.NULL, "page_size": 128,
}


def _validate_sparse_kv_offload_options(raw: Mapping[str, JsonValue]) -> None:
    unknown = raw.keys() - _SPARSE_KV_OPTION_DEFAULTS.keys()
    if unknown:
        raise ModelingError("implementation_options_unknown:sparse_kv_offload:" + ",".join(sorted(unknown)))
    options = {**_SPARSE_KV_OPTION_DEFAULTS, **raw}
    topk = wire_integer(options["topk_buffer_size"], "topk_buffer_size")
    if wire_number(options["dram_size_per_dp_gb"], "dram_size_per_dp_gb") <= 0:
        raise ModelingError("sparse_kv_offload_requires_positive_dram_size_per_dp_gb")
    if topk <= 0:
        raise ModelingError("sparse_kv_offload_requires_positive_topk_buffer_size")
    if not 0 <= wire_number(options["miss_rate"], "miss_rate") <= 1:
        raise ModelingError("sparse_kv_offload_miss_rate_must_be_in_0_1")
    for key in ("num_shared_layers", "page_size"):
        if wire_integer(options[key], key) < 1:
            raise ModelingError(f"sparse_kv_offload_{key}_must_be_positive")
    fused_copy = raw.get("use_fused_copy_sfa", not options["layerwise_kv_offload"])
    if fused_copy and not options["use_fused_overlap"] and (topk < 2048 or topk % 256):
        raise ModelingError("sparse_kv_offload_copy_sfa_requires_topk_buffer_ge_2048_aligned_256")


def _select_sparse_kv_offload_binding(
    model: ModelSpec,
    raw_config: JsonValue,
) -> Slot[RecipeLoweringBinding]:
    """Validate and bind ``ascend_sparse_kv_offload`` strictly within its declared domain."""
    if is_wire_null(raw_config) or raw_config is False:
        return EMPTY_SLOT
    if raw_config is True:
        opts_dict: JsonObject = {}
    elif isinstance(raw_config, dict):
        opts_dict = dict(raw_config)
    elif isinstance(raw_config, list):
        opts_dict = {}
        for item in raw_config:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ModelingError(f"sparse_kv_offload_option_invalid:{raw_config!r}")
            opts_dict[item[0]] = item[1]
    else:
        raise ModelingError(f"sparse_kv_offload_option_invalid:{raw_config!r}")

    if "enabled" in opts_dict:
        enabled_val = opts_dict.pop("enabled")
        if not isinstance(enabled_val, bool):
            raise ModelingError(f"sparse_kv_offload_enabled_invalid:{enabled_val!r}")
        if not enabled_val:
            return EMPTY_SLOT

    _validate_sparse_kv_offload_options(opts_dict)
    mla_layers = tuple(
        p for p in model.layer_plans
        if str(p.attention).lower() == "mla"
        and str(p.mla_variant or "") == "latent_mla"
    )
    indexed_layers = tuple(p for p in mla_layers if int(p.index_topk or 0) > 0)
    layerwise = bool(opts_dict.get("layerwise_kv_offload"))
    if not mla_layers or (not indexed_layers and not layerwise):
        return EMPTY_SLOT
    return Slot.of(RecipeLoweringBinding(
        selector="sparse_kv_offload",
        recipe_id="ascend_sparse_kv_offload",
        options=tuple(sorted(opts_dict.items())),
    ))


_BF16_FORMATS = frozenset({"bf16", "bfloat16"})


def _is_unquantized_bf16_moe(model: ModelSpec, quant_plan: Slot[RuntimeQuantPlan] = EMPTY_SLOT) -> bool:
    if not (any(str(p.ffn).lower() == "moe" for p in model.layer_plans) or model.num_experts > 0):
        return False
    q = model.quant.value if model.quant.present else None
    w_fmt = (q.expert_weight_format or q.weight_format if q is not None else model.weight_dtype).lower()
    a_fmt = (q.activation_format if q is not None else model.activation_dtype).lower()
    if w_fmt not in _BF16_FORMATS or a_fmt not in _BF16_FORMATS:
        return False
    return not quant_plan.present or not any(
        "experts" in str(coord[2]).lower() and (
            str(abi.linear_method).lower() != "dense" or str(abi.weight_dtype).lower() not in _BF16_FORMATS
            or str(abi.input_dtype).lower() not in _BF16_FORMATS or str(abi.output_dtype).lower() not in _BF16_FORMATS
        )
        for coord, abi in quant_plan.value.port_abis
    )


def _resolve_grouped_gemm_bf16_nd_option(
    model: ModelSpec, *, hw: str, track: StackTrack,
    requested_options: Mapping[str, JsonValue], dispositions: list[tuple[str, str, str]],
) -> bool:
    if not requested_options.get("grouped_gemm_bf16_nd"):
        return False
    reason = (
        "disabled_on_eager_track" if track == "eager"
        else f"unsupported_hw_family:{hw}" if hw not in A2_A3_INT_ONLY_FAMILIES
        else "requires_unquantized_bf16_moe" if not _is_unquantized_bf16_moe(model) else ""
    )
    if reason:
        dispositions.append(("grouped_gemm_bf16_nd", "dropped", reason))
        return False
    return True


def _select_grouped_nd_bf16_binding(
    model: ModelSpec, *, hw: str, quant_plan: RuntimeQuantPlan, raw_config: JsonValue,
) -> Slot[RecipeLoweringBinding]:
    """Validate and bind ``ascendc_grouped_nd_bf16`` for Arch22 unquantized BF16 MoE grouped GEMM."""
    if not raw_config or hw not in A2_A3_INT_ONLY_FAMILIES or not _is_unquantized_bf16_moe(model, Slot.of(quant_plan)):
        return EMPTY_SLOT
    return Slot.of(RecipeLoweringBinding(selector="grouped_gemm", recipe_id="ascendc_grouped_nd_bf16"))


_GENERAL_TIER_OFFLOAD_KEYS = frozenset({"kvc_ddr_ratio", "kvc_ssd_ratio", "expert_ddr_ratio"})


def _resolve_sparse_kv_offload_option(
    model: ModelSpec,
    *,
    track: StackTrack,
    requested_options: Mapping[str, JsonValue],
    dispositions: list[tuple[str, str, str]],
) -> Slot[StackPairs]:
    """Resolve optional ``sparse_kv_offload`` / ``kv_offload`` config without altering default digests."""
    raw_sparse = requested_options.get("sparse_kv_offload", JsonNull.NULL)
    raw_kv = requested_options.get("kv_offload", JsonNull.NULL)
    if is_wire_null(raw_sparse) and is_wire_null(raw_kv):
        return EMPTY_SLOT
    raw_cfg = raw_sparse if not is_wire_null(raw_sparse) else raw_kv
    if raw_cfg is False:
        return EMPTY_SLOT
    if is_wire_null(raw_sparse) and isinstance(raw_cfg, dict) and raw_cfg:
        filtered = {k: v for k, v in raw_cfg.items() if k not in _GENERAL_TIER_OFFLOAD_KEYS}
        if not filtered:
            return EMPTY_SLOT
        raw_cfg = filtered
    if isinstance(raw_cfg, dict) and "enabled" in raw_cfg:
        en = raw_cfg["enabled"]
        if not isinstance(en, bool):
            raise ModelingError(f"sparse_kv_offload_enabled_invalid:{en!r}")
        if not en:
            return EMPTY_SLOT
    binding = _select_sparse_kv_offload_binding(model, raw_cfg)
    excluded = {
        str(x).strip()
        for x in _option_array(requested_options, "exclude_optimizations")
        if str(x).strip()
    }
    if "sparse_kv_offload" in excluded or "ascend_sparse_kv_offload" in excluded:
        dispositions.append(("sparse_kv_offload", "rejected", "excluded_by_request"))
        return EMPTY_SLOT
    if track == "eager":
        dispositions.append(("sparse_kv_offload", "rejected", "eager_track_disables_sparse_kv_offload"))
        return EMPTY_SLOT
    if not binding.present:
        dispositions.append((
            "sparse_kv_offload",
            "rejected",
            "sparse_kv_offload_requires_indexed_mla_or_layerwise_offload",
        ))
        return EMPTY_SLOT
    layerwise = any(key == "layerwise_kv_offload" and bool(value) for key, value in binding.value.options)
    dispositions.append(("sparse_kv_offload", "accepted", "layerwise" if layerwise else "indexed_decode"))
    return Slot.of(binding.value.options)


_catalog_scale: Callable[[CacheFormat, CacheFormat], JsonValue] = _catalog_packed_scale_type


def _packed_scale_type(window: CacheFormat, compressed: CacheFormat) -> JsonValue:
    return project_json(_catalog_scale(window, compressed))


_A3_SPARSE_FLASH_MLA_HEADS = frozenset({16, 32, 64})
_MQSMLA_DSL_FORMATS = (CacheFormat("fp8_e4m3", 32, "bf16"), CacheFormat("fp4_e2m1", 16, "bf16"))
_MQSMLA_BF16_FORMAT = CacheFormat("bf16")
_MQSMLA_HEAD_DIM = 512
_MQSMLA_ROPE_DIM = 64


def _model_uses_mqsmla_dsl_formats(model: ModelSpec, *, requested_kv_dtype: str = "") -> bool:
    if model.cache_policy.cache_representations:
        window, compressed = (cache_format(model, region) for region in ("window", "compressed_kv"))
        return (window, compressed) == _MQSMLA_DSL_FORMATS
    if requested_kv_dtype.strip().lower() in {"bf16", "bfloat16"}:
        return False
    if str(model.kv_dtype or "").strip().lower() in {"bf16", "bfloat16"}:
        return False
    if str(model.activation_dtype).strip().lower() != "bf16":
        return False
    v41_layers = tuple(
        p for p in model.layer_plans
        if str(p.attention).lower() == "mla"
        and str(p.mla_variant or "") == "latent_mqa"
        and str(p.cache_kind or "") == "window_compressed"
    )
    return bool(v41_layers) and (
        any(p.compressor_kind == "gated_ring" for p in v41_layers)
        or is_v41_replicated_cache_model(model)
    )


def _select_mqsmla_binding(
    model: ModelSpec,
    *,
    hw: str,
    phase: str,
    parallel: ParallelSpec,
    manifest_hits: tuple[ManifestBinding, ...],
    eff_opts: Mapping[str, JsonValue] | None = None,
) -> Slot[RecipeLoweringBinding]:
    """Bind A3 SparseFlashMla (BF16) or A5 MQSMLA DSL decode recipe structurally."""
    if hw not in {"a3", "a5"} or phase not in {"decode", "mixed"} or int(parallel.cp or 1) != 1:
        return EMPTY_SLOT
    v41_layers = tuple(
        p for p in model.layer_plans
        if str(p.attention).lower() == "mla"
        and str(p.mla_variant or "") == "latent_mqa"
        and str(p.cache_kind or "") == "window_compressed"
    )
    is_gated_or_replicated = bool(v41_layers) and (
        any(p.compressor_kind == "gated_ring" for p in v41_layers)
        or is_v41_replicated_cache_model(model)
    )
    is_weighted_pool = bool(v41_layers) and any(p.compressor_kind == "weighted_pool" for p in v41_layers)
    if not (is_gated_or_replicated or (hw == "a5" and is_weighted_pool)):
        return EMPTY_SLOT
    if str(model.activation_dtype).strip().lower() != "bf16":
        return EMPTY_SLOT
    window, compressed = (cache_format(model, region) for region in ("window", "compressed_kv"))
    a5_bf16_sparse = False
    if hw == "a3":
        if not is_gated_or_replicated or window != _MQSMLA_BF16_FORMAT or compressed != _MQSMLA_BF16_FORMAT:
            return EMPTY_SLOT
    else:
        req_kv = _option_text(eff_opts, "kv_cache_dtype") if eff_opts is not None else ""
        is_bf16_kv = req_kv.strip().lower() in {"bf16", "bfloat16"} or (
            not model.cache_policy.cache_representations
            and str(model.kv_dtype or "").strip().lower() in {"bf16", "bfloat16"}
        ) or (window == _MQSMLA_BF16_FORMAT and compressed == _MQSMLA_BF16_FORMAT)
        if is_weighted_pool and is_bf16_kv:
            a5_bf16_sparse = True
        else:
            if not is_gated_or_replicated or not any(b.mechanism_id == "mqsmla_dsl_544_320" for b in manifest_hits):
                return EMPTY_SLOT
            if is_bf16_kv:
                return EMPTY_SLOT
            if (
                model.cache_policy.cache_representations
                and is_wire_null(_packed_scale_type(window, compressed))
                and (window, compressed) != _MQSMLA_DSL_FORMATS
            ):
                return EMPTY_SLOT
            if (
                (window, compressed) == _MQSMLA_DSL_FORMATS
                and eff_opts is not None
                and "installed_providers_declared" in eff_opts
                and bool(eff_opts["installed_providers_declared"])
                and "tilelang" not in _option_array(eff_opts, "installed_providers")
            ):
                return EMPTY_SLOT
    tp = max(1, int(parallel.tp or 1))
    if any(
        int(p.num_kv_heads or 0) != 1
        or int(p.head_dim or 0) != _MQSMLA_HEAD_DIM
        or int(p.qk_rope_head_dim or 0) != _MQSMLA_ROPE_DIM
        or (
            (int(p.num_heads or 0) // tp) not in _A3_SPARSE_FLASH_MLA_HEADS
            if (hw == "a3" or a5_bf16_sparse)
            else not mqsmla_heads_supported(int(p.num_heads or 0) // tp)
        )
        or (p.o_groups and int(p.o_groups) % tp != 0)
        for p in v41_layers
    ):
        return EMPTY_SLOT
    return Slot.of(RecipeLoweringBinding(
        selector="mqsmla_attention",
        recipe_id=(
            "cann_mixed_quant_sparse_flash_mla"
            if a5_bf16_sparse
            else "aclnn_mixed_quant_sparse_flash_mla"
        ),
    ))


def _select_norm_and_compressor_bindings(model: ModelSpec, *, hw: str, hw_upper: str, excluded: frozenset[str], registry: ProbedAbiRegistry,
                                         bindings: list[RecipeLoweringBinding], passes: list[str], origins: list[tuple[str, str]]) -> None:
    norm = _fact_value(model.catalog_facts, "normalization")
    has_offset = isinstance(norm, dict) and _option_flag(norm, "norm_weight_offset", False)
    if model.activation_dtype == "bf16":
        if "add_rmsnorm" not in excluded:
            if not has_offset:
                bindings.append(RecipeLoweringBinding(selector="add_rmsnorm", recipe_id="ascend_native_norm"))
                origins.append(("add_rmsnorm", "stack_profile"))
            if "residual_norm" not in excluded and "residual_norm" not in passes:
                passes.append("residual_norm")
        q = model.quant.value if (not has_offset and model.quant.present) else None
        if q is not None:
            is_mx = q.activation_format == "fp8_e4m3" and q.activation_group_size == MXFP_GROUP_SIZE and q.activation_scale_format == "fp8_e8m0" and q.activation_scale_pack == 2
            plain_int8 = q.activation_format == "int8" and registry.is_shipping_available("aclnnRmsNormDynamicQuant", hw_upper)
            for sel in (("add_rmsnorm_quant", "rmsnorm_quant") if is_mx or plain_int8 else ("add_rmsnorm_quant",) if q.activation_format == "int8" else ()):
                if sel not in excluded:
                    bindings.append(RecipeLoweringBinding(selector=sel, recipe_id="ascend_native_norm"))
                    origins.append((sel, "stack_profile"))
    if "compressor" not in excluded and any(p.compress_ratio > 0 for p in model.layer_plans) and registry.is_shipping_available("aclnnCompressor", hw_upper):
        bindings.append(RecipeLoweringBinding(selector="compressor", recipe_id="ascend_cann_compressor"))
        origins.append(("compressor", "stack_profile"))
        if "native_fusion" not in excluded and any(p.compressor_kind == "weighted_pool" for p in model.layer_plans):
            fusion, opts = next(((b, dict(b.options)) for b in bindings if b.selector == "native_fusion"), (None, {}))
            opts["roles"] = (*(r if isinstance(r := opts.get("roles"), tuple) else ()), "compressor")
            bindings[:] = [*(b for b in bindings if b is not fusion), RecipeLoweringBinding(selector="native_fusion", recipe_id="declared_native_fusion", options=tuple(opts.items()))]
            origins.append(("native_fusion", "stack_profile"))
    if (hw in {"a3", "a5"} and registry.is_shipping_available("InplacePartialRotaryMul", hw_upper)
            and "v41_rotary" not in excluded and str(model.activation_dtype).strip().lower() == "bf16" and model.layer_plans
            and (any(p.compressor_kind in {"gated_ring", "weighted_pool"} for p in model.layer_plans) or is_v41_replicated_cache_model(model))
            and all(str(p.attention).lower() == "mla" and str(p.mla_variant or "") == "latent_mqa" and str(p.cache_kind or "") == "window_compressed" for p in model.layer_plans)):
        bindings.append(RecipeLoweringBinding(selector="v41_rotary", recipe_id="v41_partial_rotary"))
        origins.append(("v41_rotary", "stack_profile"))


def _select_mla_native_fusion_binding(
    mla_binding: RecipeLoweringBinding, *, track: StackTrack, hw: str, phase: str,
    parallel: ParallelSpec, eff_opts: Mapping[str, JsonValue], excluded: frozenset[str], sparse: bool,
) -> Slot[RecipeLoweringBinding]:
    native_sparse = (hw == "a5" and sparse and not parallel.linear_sharding.placements
                     and ("preprocess_mode", "prolog_v3_learned_rope_tail") in mla_binding.options)
    if (
        mla_binding.recipe_id != "ascend_mla_prolog_v3"
        or not (track == "target" or bool(eff_opts.get("mlapo", False)) or native_sparse)
        or phase == "prefill" or str(eff_opts.get("role") or "").strip().lower() == "pd_prefill"
        or int(parallel.pcp or 1) != 1 or "mla_prolog_fusion" in excluded or "native_fusion" in excluded
    ):
        return EMPTY_SLOT
    prof = "mla_prolog_packed_int8_tile128_analytic" if any(key == "cache_layout" and value for key, value in mla_binding.options) else "mla_prolog_arch35_split_m_n_ae923905" if hw == "a5" else "preserve_workspaces"
    return Slot.of(RecipeLoweringBinding(selector="native_fusion", recipe_id="declared_native_fusion", options=(("roles", ("mla_prolog",)), ("traffic_profile", prof))))


def _has_quantized_attention_activations(model: ModelSpec) -> bool:
    if not model.quant.present:
        return False
    q = model.quant.value
    act_dt = str(model.activation_dtype or "").strip().lower()
    cats = {
        "gdn.o" if attn == "gdn" else "mla.o" if attn == "mla" else "kda.o" if attn == "kda" else "attn.o"
        for p in model.layer_plans for attn in (str(p.attention or "").lower(),)
    }
    return any(str(q.for_category(cat).activation_format or "").strip().lower() not in {"", act_dt} for cat in cats)


def _structural_excluded_optimizations(
    model: ModelSpec, *, hw: str, track: StackTrack, phase: str, stack_revision: str,
) -> frozenset[str]:
    """Structural exclusions grounded in shipped vllm-ascend release behavior."""
    attns = {str(p.attention).lower() for p in model.layer_plans} or {str(model.attention).lower()}
    has_moe = any(str(p.ffn).lower() == "moe" for p in model.layer_plans) or model.num_experts > 0
    ex: set[str] = set()
    if track != "target" and phase == "decode" and "kda" in attns:
        ex.add("tp_mc2_overlap")
    if "gdn" in attns and any(int(p.hc_lowrank or 0) > 0 for p in model.layer_plans):
        ex.add("tp_mc2_overlap")
    if hw == "a5" and has_moe and not _has_quantized_attention_activations(model):
        ex.add("tp_mc2_overlap")
    norm = _fact_value(model.catalog_facts, "normalization")
    norm_v_norm = isinstance(norm, dict) and _option_flag(norm, "v_norm", False)
    if (
        "nightly" in str(stack_revision or "").strip().lower()
        and attns == {"gqa"}
        and not norm_v_norm
        and model.layer_plans
        and all(
            p.qk_norm and not p.v_norm and not p.q_output_gate
            and int(p.qk_nope_head_dim or 0) == 0 and int(p.qk_rope_head_dim or 0) > 0
            for p in model.layer_plans
        )
    ):
        ex.update({"qkv_norm_rope", "qkv_norm_rope_fusion"})
    return frozenset(ex)


def _select_recipe_bindings(
    model: ModelSpec, *, track: StackTrack, hw: str, parallel: ParallelSpec,
    quant_plan: RuntimeQuantPlan, eff_opts: Mapping[str, JsonValue], phase: str,
    collective_policy: StackPairs = (),
) -> tuple[tuple[RecipeLoweringBinding, ...], tuple[str, ...], tuple[tuple[str, str], ...], tuple[ManifestBinding, ...]]:
    """Select ABI-grounded recipe bindings & manifest lowering passes purely structurally."""
    spec_k, sp_enabled = _option_int(eff_opts, "speculative_k", 0), bool(eff_opts.get("sp", True))
    excluded = frozenset(str(x).strip() for x in _option_array(eff_opts, "exclude_optimizations") if str(x).strip())
    raw_hits = resolve_manifest_bindings(track, Slot.of(model), hw, phase=Slot.of(phase), parallel=Slot.of(parallel), quant_plan=Slot.of(quant_plan), speculative_k=spec_k, sp_enabled=sp_enabled)
    registry, hw_upper = resolve_abi_registry(), hw.upper()
    attns = {str(p.attention).lower() for p in model.layer_plans} or {str(model.attention).lower()}
    has_moe = any(str(p.ffn).lower() == "moe" for p in model.layer_plans) or model.num_experts > 0
    has_idx = any(p.indexer for p in model.layer_plans)
    has_kpool = any(int(p.index_kpool or 1) > 1 for p in model.layer_plans)
    has_attn_res = any(int(p.residual_block_size or 0) > 0 for p in model.layer_plans)
    excluded |= _structural_excluded_optimizations(
        model, hw=hw, track=track, phase=phase, stack_revision=_option_text(eff_opts, "stack_revision"),
    )
    manifest_hits = tuple(b for b in raw_hits if b.mechanism_id not in excluded and b.lowering_pass_id not in excluded)
    bindings: list[RecipeLoweringBinding] = []
    passes = list(dict.fromkeys((b.lowering_pass_id for b in manifest_hits if b.lowering_pass_id), True))
    origins: list[tuple[str, str]] = []

    def _add(pick: Slot[RecipeLoweringBinding]) -> None:
        if pick.present:
            binding = pick.value
            bindings.append(binding)
            origins.append((binding.selector, "stack_profile"))

    if track != "eager":
        if "mla" in attns:
            mla_b = _select_mla_prolog_binding(model, hw=hw, hw_upper=hw_upper, phase=phase, parallel=parallel, quant_plan=quant_plan, eff_opts=eff_opts, registry=registry)
            _add(mla_b)
            if mla_b.present:
                _add(_select_mla_native_fusion_binding(
                    mla_b.value, track=track, hw=hw, phase=phase, parallel=parallel,
                    eff_opts=eff_opts, excluded=excluded, sparse=has_idx,
                ))
            _add(_select_mqsmla_binding(
                model, hw=hw, phase=phase, parallel=parallel, manifest_hits=manifest_hits, eff_opts=eff_opts,
            ))
        if "kda" in attns:
            scoped_projections = any(
                parallel.linear_sharding.width(role) > 1
                for role in (LinearShardingRole.LINEAR_ATTENTION.value, LinearShardingRole.ATTENTION_INPUT.value)
            )
            for kda_b in _select_kda_bindings(
                model, hw=hw, parallel=parallel, quant_plan=quant_plan, scoped_projections=scoped_projections,
            ):
                _add(Slot.of(kda_b))
        if "gdn" in attns:
            for gdn_b in _select_gdn_bindings(model, hw=hw, parallel=parallel, excluded=excluded):
                _add(Slot.of(gdn_b))
        if has_idx:
            _add(_select_indexer_binding(model, hw=hw, parallel=parallel, quant_plan=quant_plan, eff_opts=eff_opts))
        if has_kpool:
            _add(Slot.of(RecipeLoweringBinding(selector="pool_key_indexer", recipe_id="ascend_cann_keypool_caller")))
        if has_attn_res and registry.is_shipping_available("AttnResFwd", hw_upper):
            _add(Slot.of(RecipeLoweringBinding(selector="attention_residual", recipe_id="ascend_attn_res_prefix")))
        if has_moe and _option_int(eff_opts, "enable_fused_mc2", 0) > FUSED_MC2_DISABLED:
            _add(Slot.of(RecipeLoweringBinding(selector="moe_mc2", recipe_id="cann_megamoe_fusion", options=(("enable_fused_mc2", wire_integer(eff_opts["enable_fused_mc2"], "enable_fused_mc2")),), collective_policy=collective_policy)))
        if not is_wire_null(eff_opts.get("sparse_kv_offload", JsonNull.NULL)) and "sparse_kv_offload" not in excluded and "ascend_sparse_kv_offload" not in excluded:
            _add(_select_sparse_kv_offload_binding(model, eff_opts["sparse_kv_offload"]))
        if eff_opts.get("grouped_gemm_bf16_nd") and "ascendc_grouped_nd_bf16" not in excluded:
            _add(_select_grouped_nd_bf16_binding(model, hw=hw, quant_plan=quant_plan, raw_config=eff_opts["grouped_gemm_bf16_nd"]))
        q_moe = model.quant.value.for_category("moe.expert.gate_up") if model.quant.present else None
        if (hw == "a3" and "grouped_int8_caller" not in excluded and q_moe is not None and q_moe.activation_format == "int8" and q_moe.weight_format == "int8"
                and any(str(p.ffn).lower() == "moe" and p.ffn_activation == "swigluoai" for p in model.layer_plans) and registry.is_shipping_available("aclnnDequantSwigluQuant", hw_upper)):
            _add(Slot.of(RecipeLoweringBinding(selector="grouped_int8_caller", recipe_id="ascend_grouped_int32_dequant_swiglu")))
        _select_norm_and_compressor_bindings(model, hw=hw, hw_upper=hw_upper, excluded=excluded, registry=registry, bindings=bindings, passes=passes, origins=origins)

    return tuple(bindings), tuple(passes), tuple(dict.fromkeys(origins, True)), manifest_hits


def _validate_explicit_capture_sizes(
    raw_cap: JsonValue, *, eff_k: int, cudagraph_mode: str,
) -> Slot[tuple[int, ...]]:
    if is_wire_null(raw_cap):
        return EMPTY_SLOT
    if not isinstance(raw_cap, list):
        raise ModelingError(f"cudagraph_capture_sizes_invalid:{raw_cap!r}")
    parsed: list[int] = []
    for item in raw_cap:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ModelingError(f"cudagraph_capture_size_invalid:{item!r}")
        parsed.append(int(item))
    if eff_k > 0 and parsed:
        cap_warns = validate_aclgraph_capture_sizes(
            parsed, num_speculative_tokens=eff_k, cudagraph_mode=cudagraph_mode,
        )
        if cap_warns:
            raise ModelingError(cap_warns[0])
    return Slot.of(tuple(parsed))


def _resolve_capture_and_pd_options(
    requested_options: Mapping[str, JsonValue],
    *,
    track: StackTrack,
    role_norm: str,
    eff_k: int,
    draft_eager: bool,
) -> tuple[CaptureBucketRule, str, str]:
    compilation = _option_record(requested_options, "compilation_config")
    raw_cg_mode = (
        _option_text(requested_options, "cudagraph_mode")
        or _option_text(compilation, "cudagraph_mode")
        or ("NONE" if track == "eager" else "DECODE_ONLY_GRAPH_CAPTURE")
    )
    enforce_eager = _option_flag(requested_options, "enforce_eager", False) or track == "eager"
    max_seqs = _option_int(requested_options, "max_num_seqs", DEFAULT_MAX_NUM_SEQS)
    raw_cap = compilation.get(
        "cudagraph_capture_sizes", requested_options.get("cudagraph_capture_sizes", JsonNull.NULL),
    )
    explicit_cap = _validate_explicit_capture_sizes(
        raw_cap, eff_k=eff_k, cudagraph_mode=str(raw_cg_mode),
    )
    capture_rule = build_capture_bucket_rule(
        cudagraph_mode=str(raw_cg_mode),
        num_speculative_tokens=eff_k,
        max_num_seqs=max_seqs,
        explicit_capture_sizes=explicit_cap,
        enforce_eager=enforce_eager,
        enforce_eager_draft=draft_eager or bool(
            requested_options.get("enforce_eager_draft", requested_options.get("draft_enforce_eager", False))
        ),
        allow_mixed=bool(requested_options.get("allow_mixed_capture", False)),
        allow_ragged=bool(requested_options.get("allow_ragged_capture", False)),
    )
    pd_mode = str(
        requested_options.get("pd_kv_transfer_mode")
        or ("layerwise_overlap" if (role_norm in _PD_ROLES and track != "eager") else "blocking")
    ).strip().lower()
    if pd_mode not in PD_TRANSFER_MODES:
        raise ModelingError(f"pd_transfer_mode_invalid:{pd_mode!r}")
    pd_transport = str(requested_options.get("pd_kv_transport") or "direct_d2d").strip().lower()
    if pd_transport not in PD_TRANSPORT_KINDS:
        raise ModelingError(f"pd_transfer_transport_invalid:{pd_transport!r}")
    return capture_rule, pd_mode, pd_transport


def _resolve_kv_and_index_block_sizes(
    model: ModelSpec,
    parallel: ParallelSpec,
    *,
    profile_cfg: Mapping[str, JsonValue],
    requested_options: Mapping[str, JsonValue],
    eff_k: int,
    recover_ssm: bool,
) -> tuple[int, int]:
    """Resolve manager ``kv_block_size`` and backend-selected ``index_kernel_block_size``."""
    declared = requested_options.get("kv_block_size", JsonNull.NULL)
    profile = profile_cfg.get("kv_block_size", DEFAULT_KV_BLOCK_SIZE)
    resolved_kv_block = (
        wire_integer(declared, "kv_block_size") if not is_wire_null(declared)
        else wire_integer(profile, "invalid_kv_block_size") if profile and not is_wire_null(profile)
        else DEFAULT_KV_BLOCK_SIZE
    )
    if model.cache_policy.cache_allocator == "paired_sfa" and (
        is_wire_null(declared) or resolved_kv_block == VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE
    ):
        from mindie_agent.sim.catalog.paired_sfa import minimum_block_size

        resolved_kv_block = minimum_block_size(
            model,
            proposals=eff_k,
            runtime=Slot.of(Software(
                parallel=parallel,
                recover_ssm=recover_ssm,
                sharding_overrides=RuntimeShardingOverrides.from_mapping(requested_options),
                speculative_input=RuntimeSpeculativeInput.from_mapping(requested_options),
            )),
            kernel_block_size=Slot.of(VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE),
            base_block_size=resolved_kv_block,
        ) or resolved_kv_block
    raw_idx_kblock = requested_options.get("index_kernel_block_size", JsonNull.NULL)
    resolved_idx_kblock = resolve_vllm_ascend_index_kernel_block_size(
        model,
        kv_block_size=resolved_kv_block,
        explicit_kernel_block_size=Slot.of(wire_integer(raw_idx_kblock, "index_kernel_block_size")) if not is_wire_null(raw_idx_kblock) else EMPTY_SLOT,
    )
    return resolved_kv_block, resolved_idx_kblock


_BINDING_ROLES: frozenset[DeploymentRole] = frozenset({"colocated", "pd_prefill", "pd_decode", "diffusion"})
_BINDING_PHASES: frozenset[Phase] = frozenset({
    "prefill", "decode", "denoise_step", "text_encode", "vae_decode", "vision_encode",
})
_BindingCaptureMode = Literal["eager", "full", "piecewise", "mixed"]
_CAPTURE_PHASE_MODES: frozenset[_BindingCaptureMode] = frozenset({"eager", "full", "piecewise", "mixed"})
_BindingHcclMode = Literal["AI_CPU", "AIV", "CCU_MS", "CCU_SCHED", "SDMA", "HOST", "HOST_TS"]
_HCCL_BINDING_MODES: frozenset[_BindingHcclMode] = frozenset({
    "AI_CPU", "AIV", "CCU_MS", "CCU_SCHED", "SDMA", "HOST", "HOST_TS",
})
_CAPTURE_DOMAIN_UNITS: frozenset[Literal["tokens", "requests", "verify_slots", "latent_tokens"]] = frozenset({
    "tokens", "requests", "verify_slots", "latent_tokens",
})
_CAPTURE_DOMAIN_FALLBACKS: frozenset[Literal["eager", "piecewise", "reject"]] = frozenset({"eager", "piecewise", "reject"})
_PROXY_AFFINITIES: frozenset[Literal["round_robin", "chain_sticky", "load_aware", "none"]] = frozenset({
    "round_robin", "chain_sticky", "load_aware", "none",
})
_BindingKey = TypeVar("_BindingKey")
_BindingValue = TypeVar("_BindingValue")


def _binding_text(value: JsonValue, field: str) -> str:
    if not isinstance(value, str):
        raise ModelingError(f"launch_bundle_binding_text_required:{field}")
    return value


def _binding_integer(value: JsonValue, field: str) -> int:
    if type(value) is not int:
        raise ModelingError(f"launch_bundle_binding_integer_required:{field}")
    return value


def _binding_flag(value: JsonValue, field: str) -> bool:
    if not isinstance(value, bool):
        raise ModelingError(f"launch_bundle_binding_bool_required:{field}")
    return value


def _binding_phase(value: JsonValue, field: str) -> Phase:
    return stack_label(_binding_text(value, field), _BINDING_PHASES, field)


def _binding_capture_mode(value: JsonValue, field: str) -> _BindingCaptureMode:
    return stack_label(_binding_text(value, field), _CAPTURE_PHASE_MODES, field)


def _binding_hccl_mode(value: JsonValue, field: str) -> _BindingHcclMode:
    return stack_label(_binding_text(value, field), _HCCL_BINDING_MODES, field)


def _binding_pairs(
    raw: JsonValue, field: str,
    key: Callable[[JsonValue, str], _BindingKey],
    value: Callable[[JsonValue, str], _BindingValue],
) -> tuple[tuple[_BindingKey, _BindingValue], ...]:
    output: list[tuple[_BindingKey, _BindingValue]] = []
    for item in wire_array(raw, field):
        pair = wire_array(item, field)
        if len(pair) != 2:
            raise ModelingError(f"launch_bundle_binding_pair_required:{field}")
        output.append((key(pair[0], field), value(pair[1], field)))
    return tuple(output)


def _binding_capture_domain(fields: JsonObject) -> ResolvedCaptureDomainBinding:
    shapes = wire_array(fields.get("shape_signature_buckets", []), "shape_signature_buckets")
    return ResolvedCaptureDomainBinding(
        domain=_binding_text(fields["domain"], "domain"),
        units=stack_label(_binding_text(fields["units"], "units"), _CAPTURE_DOMAIN_UNITS, "units"),
        buckets=tuple(_binding_integer(size, "buckets") for size in wire_array(fields.get("buckets", []), "buckets")),
        shape_signature_buckets=tuple(
            _binding_pairs(shape, "shape_signature_buckets", _binding_text, _binding_integer) for shape in shapes
        ),
        verify_stride=_binding_integer(fields.get("verify_stride", 1), "verify_stride"),
        fallback_mode=stack_label(
            _binding_text(fields.get("fallback_mode", "eager"), "fallback_mode"),
            _CAPTURE_DOMAIN_FALLBACKS, "fallback_mode",
        ),
    )


class VllmAscendStackAdapter:
    """Authoritative ``RuntimeStackAdapter`` implementation for ``vllm-ascend``."""

    stack_id = STACK_ID
    stack_label = VLLM_ASCEND_STACK_ID
    default_stack_revision = DEFAULT_STACK_REVISION

    def __init__(self) -> None:
        self._codec = VllmAscendLaunchCodec()

    def runtime_policy(self) -> StackRuntimePolicy:
        from .profiles import (
            apply_arch_weight_nz_policy,
            bind_mechanism_recipes,
            project_recipe_binding,
            runtime_capture_rule,
            shipping_collective_policy,
            simulation_config,
            sync_moe_route_on_runtime,
        )
        from .quant_policy import (
            VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE,
            resolve_vllm_ascend_index_kernel_block_size,
        )
        from .speculative import (
            DEFAULT_MTP_K,
            ZERO_NEURAL_DRAFT_METHODS,
            attach_default_speculative_companion,
            serving_rules_summary,
        )

        return StackRuntimePolicy(
            speculation=SpeculativeCompanionPolicy(
                default_proposals=DEFAULT_MTP_K,
                zero_neural_methods=ZERO_NEURAL_DRAFT_METHODS,
                companion_methods=frozenset({"eagle", "eagle3", "dflash", "dflash2", "draft_model"}),
                attach_companion=Slot.of(attach_default_speculative_companion),
                summarize=Slot.of(serving_rules_summary),
            ),
            recommend_config=Slot.of(simulation_config),
            collective_policy=Slot.of(shipping_collective_policy),
            project_weight_layout=Slot.of(apply_arch_weight_nz_policy),
            project_moe_route=Slot.of(sync_moe_route_on_runtime),
            project_recipe=Slot.of(project_recipe_binding),
            bind_recipe_intents=Slot.of(bind_mechanism_recipes),
            decode_capture_rule=Slot.of(runtime_capture_rule),
            mla_preprocess_mode=Slot.of(_mla_preprocess_mode),
            index_kernel_block_size=Slot.of(VLLM_ASCEND_INDEX_KERNEL_BLOCK_SIZE),
            validate_index_block_size=Slot.of(resolve_vllm_ascend_index_kernel_block_size),
            reject_dual_batch_overlap=True,
            quantized_kv_producer_overrides=True,
            profile_kv_pool_startup=True,
        )

    def capability_catalog(self, stack_revision: str = DEFAULT_STACK_REVISION) -> FrameworkCapabilityCatalog:
        return capability_catalog(stack_revision)

    def qualify_policy(self, policy: EngineFeatureEssenceIR, ctx: QualificationContext) -> QualifiedPolicy:
        return qualify_policy(policy, ctx)

    def resolve_deployment_binding(self, qualified: QualifiedPolicy, ctx: QualificationContext) -> ResolvedDeploymentBinding:
        return resolve_deployment_binding(qualified, ctx)

    def decode_launch_config(self, raw_input: Path | str) -> tuple[LaunchConfigIngress, ...]:
        return self._codec.decode_launch_config(raw_input)

    def decode_deployment_binding(self, row: Mapping[str, JsonValue]) -> ResolvedDeploymentBinding:
        if row.get("schema_version") != "mindie.deployment-binding/1":
            raise ModelingError("launch_bundle_invalid_binding_schema")
        return AscendDeploymentBinding(
            binding_sha256=_binding_text(row["binding_sha256"], "binding_sha256"),
            stack_id=_binding_text(row["stack_id"], "stack_id"),
            stack_revision=_binding_text(row["stack_revision"], "stack_revision"),
            role=stack_label(_binding_text(row["role"], "role"), _BINDING_ROLES, "role"),
            hw_arch=_binding_text(row["hw_arch"], "hw_arch"),
            hccl_expansion_by_comm=_binding_pairs(row["hccl_expansion_by_comm"], "hccl_expansion_by_comm", _binding_text, _binding_hccl_mode),
            capture_mode_by_phase=_binding_pairs(row["capture_mode_by_phase"], "capture_mode_by_phase", _binding_phase, _binding_capture_mode),
            capture_domains=tuple(_binding_capture_domain(wire_mapping(domain, "capture_domains"))
                                  for domain in wire_array(row.get("capture_domains", []), "capture_domains")),
            ordered_ranks=tuple(_binding_integer(rank, "ordered_ranks") for rank in wire_array(row.get("ordered_ranks", []), "ordered_ranks")),
            placement_sha256=_binding_text(row.get("placement_sha256", ""), "placement_sha256"),
            kv_transfer_protocol=KvTransferProtocol(_binding_text(row.get("kv_transfer_protocol", KvTransferProtocol.NONE.value), "kv_transfer_protocol")),
            proxy_router_affinity=stack_label(
                _binding_text(row.get("proxy_router_affinity", "none"), "proxy_router_affinity"),
                _PROXY_AFFINITIES, "proxy_router_affinity",
            ),
            abi_pins=_binding_pairs(row.get("abi_pins", []), "abi_pins", _binding_text, _binding_text),
            operating_batch_size=_binding_integer(row.get("operating_batch_size", 1), "operating_batch_size"),
            rank_nodes=_binding_pairs(row.get("rank_nodes", []), "rank_nodes", _binding_integer, _binding_integer),
            mesh_axis_sizes=_binding_pairs(row.get("mesh_axis_sizes", []), "mesh_axis_sizes", _binding_text, _binding_integer),
            policy_sha256=_binding_text(row.get("policy_sha256", ""), "policy_sha256"),
            force_eplb=_binding_flag(row.get("force_eplb", False), "force_eplb"),
            sequence_parallel=_binding_flag(row.get("sequence_parallel", False), "sequence_parallel"),
            eplb=_binding_flag(row.get("eplb", False), "eplb"),
            kv_quant_format_id=_binding_text(row.get("kv_quant_format_id", "BF16"), "kv_quant_format_id"),
            speculative_method=_binding_text(row.get("speculative_method", "none"), "speculative_method"),
            speculative_tokens=_binding_integer(row.get("speculative_tokens", 0), "speculative_tokens"),
            verify_stride=_binding_integer(row.get("verify_stride", 1), "verify_stride"),
            draft_checkpoint_ref=_binding_text(row.get("draft_checkpoint_ref", ""), "draft_checkpoint_ref"),
            checkpoint_ref=_binding_text(row.get("checkpoint_ref", ""), "checkpoint_ref"),
            weight_format=_binding_text(row.get("weight_format", "BF16"), "weight_format"),
            max_model_len=_binding_integer(row.get("max_model_len", 32768), "max_model_len"),
            host=_binding_text(row.get("host", ""), "host"),
            port=_binding_integer(row.get("port", 0), "port"),
            kv_connector=_binding_text(row.get("kv_connector", ""), "kv_connector"),
        )

    def emit_launch_bundle(
        self, plan: LaunchPlan, binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
        *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME,
    ) -> dict[str, str]:
        return self._codec.emit_launch_bundle(plan, binding, runtime_by_role=runtime_by_role)

    def verify_launch_bundle(
        self, bundle: Mapping[str, str], plan: LaunchPlan,
        binding: ResolvedDeploymentBinding | tuple[ResolvedDeploymentBinding, ...],
        *, runtime_by_role: LaunchRuntimeByRole = EMPTY_LAUNCH_RUNTIME,
    ) -> JsonObject:
        return self._codec.verify_launch_bundle(bundle, plan, binding, runtime_by_role=runtime_by_role)

    def capabilities(self) -> StackCapabilitySpec:
        manifest = normalize_runtime_wire(load_vllm_ascend_manifest())
        manifest["has_launch_codec"] = True
        return manifest_capabilities(manifest)

    def default_checkpoint_for(
        self, canonical_model: str, hardware: Hardware,
    ) -> Slot[str]:
        if hardware_backend_kind(hardware) != "ascend":
            return Slot()
        repo = default_checkpoint_repo(canonical_model, normalize_hw_family(hardware))
        return Slot.of(repo.value) if repo.found else Slot()

    def resolve_options(
        self,
        model: ModelSpec,
        hardware: Hardware,
        parallel: ParallelSpec,
        *,
        role: str,
        track: StackTrack,
        requested_options: Mapping[str, JsonValue],
        field_origins: Mapping[str, str],
    ) -> ResolvedStackOptions:
        """[Cohesive-Pipeline] Resolve requested and profile options into frozen ``ResolvedStackOptions``."""
        _ensure_supported_domain(model)
        hw = _ensure_supported_hardware(hardware)
        if track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_invalid:{track!r}")

        requested: JsonObject = dict(requested_options)
        launch_env = _option_record(requested, "env_vars")
        if "pp_layer_partition" not in requested and "VLLM_PP_LAYER_PARTITION" in launch_env:
            requested["pp_layer_partition"] = list(parse_pp_layer_partition(
                _option_text(launch_env, "VLLM_PP_LAYER_PARTITION"), pipeline_size=parallel.pp,
            ))
        requested_options = requested
        role_norm = str(role or "colocated").strip().lower()
        if role_norm not in _VALID_ROLES:
            raise ModelingError(f"stack_role_invalid:{role!r}")
        profile_cfg = simulation_config(model, hardware.sku, hw, role=Slot.of(role_norm), model=Slot.of(model))
        dispositions: list[tuple[str, str, str]] = []

        raw_opt_mode = requested_options.get("optimization_mode", JsonNull.NULL)
        if is_wire_null(raw_opt_mode):
            opt_mode: StackOptimizationMode = "modeling" if track == "target" else "simulation"
        else:
            mode_str = str(raw_opt_mode).strip().lower()
            if mode_str not in STACK_OPTIMIZATION_MODES:
                raise ModelingError(f"optimization_mode_invalid:{raw_opt_mode!r}")
            opt_mode = stack_label(mode_str, STACK_OPTIMIZATION_MODES, "optimization_mode")

        tut_flags = _option_record(profile_cfg, "tutorial_flags")
        eff_kv = _validate_kv_cache_dtype(
            _option_text(requested_options, "kv_cache_dtype", _option_text(tut_flags, "kv_cache_dtype")),
            hw,
        )
        sfa_sparse = model_uses_sfa_sparse(model) or model.cache_policy.cache_allocator == "paired_sfa"
        if (parallel.cp > 1 and sfa_sparse
                and requested_options.get("enable_sfa_dcp_sharded_indexer") is False and parallel.cp not in {
            parallel.pcp, parallel.tp * parallel.pcp,
        }):
            raise ModelingError(f"sfa_dcp_must_equal_tp:dcp={parallel.cp},pcp={parallel.pcp},tp={parallel.tp}")
        validate_dcp_cache(model, parallel.cp, model.kv_dtype if eff_kv in {"", "auto"} else eff_kv)
        validate_a3_colocated_mla_int8_kv(model, hw, role_norm, eff_kv)
        if (
            hw in A2_A3_INT_ONLY_FAMILIES
            and eff_kv.strip().lower() == "turboquant_4bit_nc"
            and extract_model_capabilities(model, arch=hw).get("has_csa2_compressed_indexer")
        ):
            idx_explicit = _option_flag(requested_options, "indexer_kv_dtype_explicit", False)
            idx_dtype = _option_text(requested_options, "indexer_kv_dtype").strip().lower()
            if not idx_explicit or idx_dtype != "int8":
                raise ModelingError(
                    f"turboquant_dsv4_requires_explicit_int8_indexer_kv_dtype:{hw}:"
                    f"indexer_kv_dtype={idx_dtype or 'unset'}:explicit={idx_explicit}"
                )

        spec_obj, spec_method, eff_k, draft_eager = _resolve_speculative_option(
            model, hw=hw, parallel=parallel, role_norm=role_norm,
            requested_options=requested_options, effective_kv=eff_kv,
            dispositions=dispositions,
        )

        has_moe_layers = any(str(layer.ffn).lower() == "moe" for layer in model.layer_plans)
        has_gdn_layers = any(str(layer.attention).lower() == "gdn" for layer in model.layer_plans)
        kda_hc = any(layer.attention == "kda" and layer.hc_mult > 1 for layer in model.layer_plans)
        norm_facts = _fact_value(model.catalog_facts, "normalization")
        standalone_gemma_norm = isinstance(norm_facts, dict) and _option_flag(norm_facts, "standalone_gemma_rmsnorm", False)
        sp_requested = requested_options.get("sp", JsonNull.NULL)
        if is_wire_null(sp_requested):
            sp_requested = requested_options.get("enable_flashcomm1", JsonNull.NULL)
        if not isinstance(sp_requested, bool) and not is_wire_null(sp_requested):
            raise ModelingError(f"sp_requires_bool:{sp_requested!r}")
        if (
            requested_options.get("enable_flashcomm1") is True
            and parallel.tp > 1
            and (
                (parallel.ep == 1 and not has_moe_layers and parallel.pp == 1 and has_gdn_layers)
                or (
                    parallel.ep > 1 and parallel.pp > 1 and has_moe_layers
                    and flashcomm1_pipeline_supported(parallel.pp, True, kda_with_hyper_connections=kda_hc)
                )
            )
        ):
            sp_requested = True
        explicit_sp = Slot.of(sp_requested) if isinstance(sp_requested, bool) else EMPTY_SLOT
        sp_enabled = explicit_sp.value_or(track != "eager" and _option_flag(profile_cfg, "sp", True))
        if track != "eager" and parallel.tp > 1 and parallel.ep > 1 and parallel.pp == 1 and any(
            layer.residual_block_size and layer.attention == "kda" for layer in model.layer_plans
        ) and (not explicit_sp.present or not any(layer.indexer for layer in model.layer_plans)):
            sp_enabled = True
        if track != "eager" and parallel.tp > 1 and parallel.ep > 1 and parallel.pp == 1 and has_moe_layers and standalone_gemma_norm:
            sp_enabled = True

        capture_rule, pd_mode, pd_transport = _resolve_capture_and_pd_options(
            requested_options, track=track, role_norm=role_norm, eff_k=eff_k, draft_eager=draft_eager,
        )
        additional: JsonObject = {}
        explicit_additional = False
        for extra_key in ("stack_extra_config", "additional_config"):
            raw_entry = requested_options.get(extra_key)
            if raw_entry is not None and not is_wire_null(raw_entry):
                explicit_additional = True
                additional.update(wire_mapping(raw_entry, extra_key))
        if not explicit_sp.present and (
            additional.get("enable_flashcomm1") is True
            or _option_text(launch_env, "VLLM_ASCEND_ENABLE_FLASHCOMM1").strip().lower() in {"1", "true"}
        ):
            explicit_sp, sp_enabled = Slot.of(True), True
            requested["sp"] = True
        if sp_enabled and parallel.tp > 1 and parallel.ep > 1 and not flashcomm1_pipeline_supported(
            parallel.pp, True, kda_with_hyper_connections=any(
                layer.attention == "kda" and layer.hc_mult > 1 for layer in model.layer_plans
            ),
        ):
            raise ModelingError(SP_MOE_PIPELINE_REASON)
        baseline_mc2 = requested_options.get("enable_fused_mc2")
        if "enable_fused_mc2" in additional:
            baseline_mc2 = requested["enable_fused_mc2"] = additional["enable_fused_mc2"]
        elif baseline_mc2 is None:
            baseline_mc2 = tut_flags.get("enable_fused_mc2")
        quant_name = _option_text(requested_options, "target_quant_projection") or (
            model.quant.value.name if model.quant.present else ""
        )
        if baseline_mc2 is not None and not is_wire_null(baseline_mc2) and a5_w8a8_dynamic_level3(
            hw, wire_integer(baseline_mc2, "enable_fused_mc2"), quant_name,
        ):
            raise ModelingError(NGP18_REASON)
        baseline_mso = _option_flag(requested_options, "multistream_overlap_shared_expert",
                                    bool(profile_cfg["multistream_overlap_shared_expert"]))
        profile_mc2, _, mc2_disps = resolve_fused_mc2_and_mso(
            arch=hw, model=model, parallel=parallel,
            requested_fused_mc2=Slot.of(wire_integer(baseline_mc2, "enable_fused_mc2"))
            if baseline_mc2 is not None and not is_wire_null(baseline_mc2) else EMPTY_SLOT,
            requested_mso=baseline_mso,
        )
        config: JsonObject = {key: value for key, value in requested_options.items() if key in _BASELINE_CONFIG_FIELDS}
        config.update(enable_fused_mc2=profile_mc2, multistream_overlap_shared_expert=baseline_mso)
        config.update(additional)
        extra_scoped_tp = _fine_grained_tp_options(config, requested_options, parallel, role_norm)
        phase = str(requested_options.get("phase") or ("prefill" if role_norm == "pd_prefill" else "decode"))
        stack_revision = _option_text(requested_options, "stack_revision") or _option_text(requested_options, "stack_version")
        if track == "shipping" and stack_revision in {"", DEFAULT_STACK_REVISION}:
            stack_revision = StackReleasePin.ASCEND_V0340RC1.value
        validate_qsa_stack_release(model, hw, stack_revision)
        excluded = frozenset(str(value) for value in _option_array(requested_options, "exclude_optimizations"))
        excluded |= _structural_excluded_optimizations(
            model, hw=hw, track=track, phase=phase, stack_revision=stack_revision,
        )
        active_bindings = resolve_manifest_bindings(
            track, Slot.of(model), hw, phase=Slot.of(phase), parallel=Slot.of(parallel), speculative_k=eff_k, sp_enabled=sp_enabled,
        )
        active_bindings = tuple(binding for binding in active_bindings if binding.mechanism_id not in excluded)
        providers = _resolve_provider_packages(
            requested_options, track=track,
            modeled_megamoe="enable_fused_mc2" not in additional and (
                profile_mc2 >= FUSED_MC2_MEGAMOE_ROUTED
                or (hw != "a5" and any(binding.mechanism_id == "cann_megamoe_fusion" for binding in active_bindings))
            ),
            modeled_mqsmla_dsl=(
                hw == "a5"
                and any(binding.mechanism_id == "mqsmla_dsl_544_320" for binding in active_bindings)
                and _model_uses_mqsmla_dsl_formats(
                    model, requested_kv_dtype=_option_text(requested_options, "kv_cache_dtype"),
                )
            ),
        )
        flashcomm = requested_options.get("enable_flashcomm1")
        flashcomm_override = Slot.of(flashcomm) if isinstance(flashcomm, bool) else explicit_sp
        sealed = _solve_additional_config(
            model, parallel, hw=hw, role=role_norm, capture=capture_rule, requested=requested_options,
            spec_method=spec_method, spec_k=eff_k, draft_eager=draft_eager, kv_dtype=eff_kv,
            sp=flashcomm_override, raw=config, providers=providers, stack_revision=stack_revision,
        )
        validate_mc2_hardware_guards(
            hw, parallel, combine_quant_mode=sealed.combine_quant_mode, mc2_comm_alg=sealed.mc2_comm_alg,
        )
        for key, value in (
            ("enable_force_eplb", sealed.enable_force_eplb),
            ("enable_mlapo", sealed.enable_mlapo),
            ("mix_placement", sealed.mix_placement),
        ):
            if key in additional or (key in requested and not is_wire_null(requested[key])):
                requested[key] = value
        force_eplb = requested_options.get(
            "enable_force_eplb", "force_eplb" in _option_array(requested_options, "optimizations"),
        )
        if not isinstance(force_eplb, bool):
            raise ModelingError(f"enable_force_eplb_requires_bool:{force_eplb!r}")
        eplb_caller = "off"
        eplb_transport = ""
        if force_eplb:
            selected_eplb_mode = force_eplb_mode(
                hw, moe=any(layer.ffn == "moe" for layer in model.layer_plans),
                sp=sp_enabled, tp=parallel.tp, dp=parallel.dp, ep=parallel.ep, dcp=parallel.cp, pcp=parallel.pcp,
            )
            if not selected_eplb_mode.present:
                raise ModelingError(f"force_eplb_requires_compatible_communicator:{hw}:tp={parallel.tp}:dp={parallel.dp}:ep={parallel.ep}:dcp={parallel.cp}")
            eplb_caller = selected_eplb_mode.value
            transport = _option_text(requested_options, "moe_comm_mode")
            if not transport:
                transport = "allgather" if hw.upper() == "A2" and (
                    parallel.ep < _A2_MC2_MIN_EP_WORLD_SIZE
                    or model.num_experts // parallel.ep > _A2_MC2_MAX_EXPERTS_PER_RANK
                ) else "mc2"
            if transport not in {"allgather", "alltoall", "mc2"}:
                raise ModelingError(f"force_eplb_moe_comm_mode_unsupported:{transport}")
            eplb_transport = transport
        if force_eplb and "force_eplb" in excluded:
            raise ModelingError("conflicting_feature_request:force_eplb")

        raw_mamba_mode = requested_options.get("mamba_cache_mode")
        mamba_mode_slot = (
            Slot.of(raw_mamba_mode.strip().lower())
            if isinstance(raw_mamba_mode, str) and raw_mamba_mode.strip()
            else EMPTY_SLOT
        )
        kv_xfer_slot = parse_recover_ssm_kv_transfer(requested_options.get("kv_transfer_config"))
        recoverssm = resolve_recover_ssm_policy(
            model, track=track, parallel=parallel, spec_method=spec_method,
            proposal_count=eff_k,
            opt_in_replayssm=_option_flag(requested_options, "use_replayssm", False) or _option_flag(requested_options, "recover_ssm", False),
            enable_prefix_caching=_option_flag(requested_options, "enable_prefix_caching", False),
            mamba_cache_mode=mamba_mode_slot,
            kv_transfer_config=kv_xfer_slot,
            active_bindings=active_bindings,
        )
        dispositions.append((
            "recoverssm",
            "accepted" if recoverssm.enabled else "skipped",
            recoverssm.reason,
        ))

        eff_mc2 = sealed.enable_fused_mc2 + (
            (2 if sealed.megamoe_shared_expert_fusion else 1)
            if sealed.enable_fused_mc2 and sealed.mega_moe_supported else 0
        )
        eff_mso = sealed.multistream_overlap_shared_expert and (
            model.num_shared_experts > 0 or any(layer.num_shared_experts > 0 for layer in model.layer_plans)
        )
        if "enable_fused_mc2" not in additional and "multistream_overlap_shared_expert" not in additional:
            dispositions.extend(mc2_disps)
        if profile_mc2 > 0 and sealed.mega_moe_supported and sealed.enable_fused_mc2 == 0:
            dispositions.append(("enable_fused_mc2", "downgraded", "megamoe_model_ineligible"))

        cpu_length_sync = _qwen4_exp_decision(
            model, hw=hw, parallel=parallel, requested=requested_options, method=spec_method,
        )
        if cpu_length_sync.sparse_kv_offload_rejected_reason:
            raise ModelingError(cpu_length_sync.sparse_kv_offload_rejected_reason)

        sparse_offload_opts = _resolve_sparse_kv_offload_option(
            model, track=track, requested_options=requested_options, dispositions=dispositions,
        )

        has_comm = (parallel.tp * parallel.ep * parallel.pp * parallel.pcp) > 1
        stream_policy = _build_stream_overlap_policy(
            hardware, model, track=track, eff_mso=eff_mso, has_comm=has_comm,
        )
        coll_dict = shipping_collective_policy(hw, role=Slot.of(role_norm), model=Slot.of(model)).value_or({})
        raw_expansion: str | int | None = None
        for src_map, key in (
            (requested_options, "hccl_op_expansion_mode"),
            (requested_options, "hcclOpExpansionMode"),
            (launch_env, "HCCL_OP_EXPANSION_MODE"),
            (launch_env, "hcclOpExpansionMode"),
        ):
            cand = src_map.get(key)
            if isinstance(cand, (str, int)) and not isinstance(cand, bool) and str(cand).strip():
                raw_expansion = cand
                break
        if raw_expansion is not None and str(raw_expansion).strip().upper() not in {"", "UNSPECIFIED", "0"}:
            mode, forced_only = decode_hccl_expansion_mode(raw_expansion, hw)
            if (hw, mode) != ("a2", "HOST_TS"):
                mode = parse_runtime_env_semantics(
                    {"HCCL_OP_EXPANSION_MODE": mode}, soc_arch=hw,
                ).hccl_op_expansion_mode
            coll_dict.update(
                process_env_mode=mode,
                executor=mode.lower(),
                oneshot_active=mode in {"AIV", "CCU_SCHED", "CCU_MS"},
                provenance="env_explicit",
                forced_only=forced_only,
            )
        resolved_kv_block, resolved_idx_kblock = _resolve_kv_and_index_block_sizes(
            model,
            parallel,
            profile_cfg=profile_cfg,
            requested_options=requested_options,
            eff_k=eff_k,
            recover_ssm=recoverssm.enabled,
        )

        effective_mechanisms: list[tuple[str, StackValue]] = [
            ("optimization_mode", opt_mode),
            ("role", role_norm),
            ("phase", phase),
            ("stack_revision", stack_revision),
            ("dense_sp_model_gated", True),
            ("moe_dynamic_comm_enabled", True),
            ("moe_dynamic_default_max_seqs", _MOE_DYNAMIC_DEFAULT_MAX_SEQS),
            ("exclude_optimizations", tuple(sorted(
                str(x).strip() for x in _option_array(requested_options, "exclude_optimizations") if str(x).strip()
            ))),
            ("include_proposed_pr", bool(requested_options.get("include_proposed_pr", track in {"proposed", "target"}))),
            ("kv_cache_dtype", eff_kv),
            ("kv_cache_dtype_explicit", _option_flag(requested_options, "kv_cache_dtype_explicit", False)),
            ("indexer_kv_dtype", str(requested_options.get("indexer_kv_dtype") or tut_flags.get("indexer_kv_dtype") or "")),
            ("indexer_kv_dtype_explicit", bool(requested_options.get("indexer_kv_dtype_explicit", False))),
            ("kv_block_size", resolved_kv_block),
            ("index_kernel_block_size", resolved_idx_kblock),
            ("max_num_seqs", _option_int(requested_options, "max_num_seqs", DEFAULT_MAX_NUM_SEQS)),
            ("max_num_batched_tokens", _option_int(requested_options, "max_num_batched_tokens", 0)),
            ("prompt_tokens", _option_int(requested_options, "prompt_tokens", 0)),
            ("pp_layer_partition", stack_partition(requested_options.get("pp_layer_partition", JsonNull.NULL)).value_or(())),
            ("draft_max_model_len", _option_int(requested_options, "draft_max_model_len", 0)),
            ("sp", sp_enabled),
            ("enable_force_eplb", force_eplb),
            ("force_eplb_mode", eplb_caller),
            ("mlapo", bool(requested_options.get("enable_mlapo", requested_options.get("mlapo", profile_cfg.get("mlapo", False))))),
            ("is_strided_kv_cache", (
                bool(requested_options["is_strided_kv_cache"])
                if not is_wire_null(requested_options.get("is_strided_kv_cache", JsonNull.NULL)) else JsonNull.NULL
            )),
            ("enable_fused_mc2", eff_mc2),
            ("multistream_overlap_shared_expert", eff_mso),
            ("engram_cpu_offload", bool(requested_options.get("engram_cpu_offload", profile_cfg.get("engram_cpu_offload", False)))),
            ("enable_weight_nz_layout", bool(requested_options.get("enable_weight_nz_layout", hw in A2_A3_INT_ONLY_FAMILIES))),
            ("spec_method", spec_method),
            ("speculative_k", eff_k),
            ("recoverssm_enabled", recoverssm.enabled),
            ("enable_prefix_caching", bool(requested_options.get("enable_prefix_caching", False))),
            ("recoverssm_kind", recoverssm.kind),
            ("recoverssm_owner_count", recoverssm.owner_count),
            ("recoverssm_source_ref", recoverssm.source_ref),
            ("pd_kv_transfer_mode", pd_mode),
            ("pd_kv_transport", pd_transport),
            ("chunked_prefill", bool(requested_options.get("enable_chunked_prefill", requested_options.get("chunked_prefill", True)))),
            ("async_scheduling", bool(requested_options.get("async_scheduling", False))),
            ("target_quant_projection", str(requested_options.get("target_quant_projection") or "")),
            ("field_origin_count", len(field_origins)),
        ]
        effective_mechanisms.extend(providers.metadata_fields().items())
        if eplb_transport:
            effective_mechanisms.append(("force_eplb_transport", eplb_transport))
        if mamba_mode_slot.present:
            effective_mechanisms.append(("mamba_cache_mode", mamba_mode_slot.value))
        if kv_xfer_slot.present:
            effective_mechanisms.append((
                "kv_transfer_config",
                {"kv_connector": kv_xfer_slot.value.connector, "kv_role": kv_xfer_slot.value.role},
            ))
        if "kv_trace" in config:
            effective_mechanisms.append(("kv_trace", {"enabled": sealed.kv_trace.enabled, "action": sealed.kv_trace.action}))
        if cpu_length_sync.applies:
            effective_mechanisms.append(("qwen4_exp_length_sync", cpu_length_sync.to_dict()))
        project_sealed = explicit_additional or "scoped_tp_config" in requested_options
        gather = mtp_lm_head_allgather(
            spec_method, eff_k, tp=parallel.tp,
            vocab_tp=sealed.finegrained_tp_config.lmhead_tensor_parallel_size
            if project_sealed else parallel.linear_sharding.width("logits"),
        )
        if gather.present:
            effective_mechanisms.append(("mtp_lm_head_allgather_passes", gather.value.total_passes))
        if project_sealed:
            fine = sealed.finegrained_tp_config
            effective_mechanisms.append(("lmhead_tensor_parallel_size", fine.lmhead_tensor_parallel_size))
            if explicit_additional:
                effective_mechanisms.append(("enable_shared_expert_dp", sealed.enable_shared_expert_dp))
            if "weight_nz_mode" in config:
                effective_mechanisms.append(("weight_nz_mode", sealed.weight_nz_mode))
            fine_input = _option_record(config, "finegrained_tp_config")
            if extra_scoped_tp or fine_input.keys() & _SCOPED_TP_FIELDS.values():
                scoped_widths = {
                    "lmhead_tp": fine.lmhead_tensor_parallel_size,
                    "embedding_tp": fine.embedding_tensor_parallel_size,
                    "oproj_tp": fine.oproj_tensor_parallel_size,
                    "mlp_tp": fine.mlp_tensor_parallel_size,
                    **({"qkv_iproj_tp": fine.qkv_iproj_tensor_parallel_size}
                       if _SCOPED_TP_FIELDS["qkv_iproj_tp"] in fine_input else {}),
                    **({"shared_expert_tp": fine.shared_expert_tensor_parallel_size}
                       if _SCOPED_TP_FIELDS["shared_expert_tp"] in fine_input else {}),
                    **extra_scoped_tp,
                    **({"g_proj_tp": fine.gproj_tensor_parallel_size}
                       if _SCOPED_TP_FIELDS["g_proj_tp"] in fine_input else {}),
                }
                # The configured DP group is still created. A constructor that
                # omits prefix does not enter the token-exchange path in
                # _resolve_vocab_parallel_plan, so just the base TP axis remains.
                if fine.embedding_tensor_parallel_size > 1 and stack_revision == StackReleasePin.ASCEND_V0340RC1.value:
                    architectures = _fact_value(model.catalog_facts, "architectures")
                    if isinstance(architectures, (tuple, list)) and any(
                        isinstance(name, str) and name in RC1_UNPREFIXED_EMBEDDING_ARCHITECTURES for name in architectures
                    ):
                        scoped_widths["embedding_tp"] = 1
                effective_mechanisms.append(("scoped_tp_config", project_json(scoped_widths)))
                placements: JsonObject = {
                    _SCOPED_LINEAR_ROLES[key].value: width for key, width in scoped_widths.items()
                    if key in _SCOPED_LINEAR_ROLES and width > 1
                }
                if role_norm == "pd_decode" and placements:
                    effective_mechanisms.append(("scoped_linear_sharding", placements))
        if sparse_offload_opts.present:
            effective_mechanisms.append(("sparse_kv_offload", project_json(sparse_offload_opts.value)))
        if _resolve_grouped_gemm_bf16_nd_option(
            model, hw=hw, track=track, requested_options=requested_options, dispositions=dispositions,
        ):
            effective_mechanisms.append(("grouped_gemm_bf16_nd", True))
        requested_pairs = tuple(
            sorted((str(k), v) for k, v in requested_options.items() if k != "speculative")
        )
        return ResolvedStackOptions(
            stack_id=VLLM_ASCEND_STACK_ID,
            track=track,
            requested_mechanisms=requested_pairs,
            effective_mechanisms=tuple(effective_mechanisms),
            dispositions=tuple(dispositions),
            capture_rule=Slot.of(capture_rule),
            graph_capture_mode=capture_rule.mode,
            graph_capture_keys=capture_rule.full_keys,
            piecewise_capture_keys=capture_rule.piecewise_keys,
            splitting_ops=_splitting_ops_for_model(model),
            speculative=spec_obj,
            stream_policy=Slot.of(stream_policy),
            collective_policy=tuple(sorted(coll_dict.items())),
        )

    def resolve_quant_instantiation(
        self,
        model: ModelSpec,
        checkpoint: CheckpointQuantMap,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
        *,
        role: str,
        phase: str,
    ) -> RuntimeQuantPlan:
        _ensure_supported_domain(model)
        _ensure_supported_hardware(hardware)
        instantiated_checkpoint = checkpoint
        if checkpoint.source_format == "explicit_synthetic_preset" and model.quant.present:
            kda_float_roles = (
                ("b", "b_proj"), ("f_a", "f_a_proj"), ("f_b", "f_b_proj"), ("g", "g_proj"), ("o", "o_proj"),
            )
            mla_float_roles = (
                ("mla.g", "g_proj"), ("mla.o", "o_proj"),
                ("indexer.wk", "indexer.wk"), ("indexer.weights", "indexer.weights_proj"),
            )
            paired_sfa = model.cache_policy.cache_allocator == "paired_sfa"
            mxfp_preset = checkpoint.model_quant_type in _SYNTHETIC_MXFP_PRESETS
            ignored = list(checkpoint.ignored_modules)
            for layer in model.layer_plans:
                layer_id = layer.native_layer_id if layer.native_layer_id >= 0 else layer.index
                quant = projection_quant(model.quant.value, layer)
                if layer.attention == "kda" and not layer.gate_rank:
                    if compute_dtype_for(quant, "kda.q")[1] == model.activation_dtype:
                        continue
                    ignored.extend(
                        f"model.layers.{layer_id}.{attention}.{port}"
                        for category, port in kda_float_roles
                        if quant.for_category(f"kda.{category}").format_for(f"kda.{category}") == model.activation_dtype
                        for attention in ("self_attn", "linear_attn")
                    )
                elif layer.attention == "mla":
                    gated_paired_mxfp = paired_sfa and mxfp_preset and layer.mla_output_gate and layer.indexer
                    ignored.extend(
                        f"model.layers.{layer_id}.self_attn.{port}"
                        for category, port in mla_float_roles
                        if gated_paired_mxfp
                        or quant.for_category(category).format_for(category) == model.activation_dtype
                    )
                elif layer.attention == "gdn":
                    if quant.format_for("gdn") == model.activation_dtype:
                        ignored.extend(
                            f"model.layers.{layer_id}.linear_attn.{port}"
                            for port in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
                        )
                elif layer.attention == "gqa":
                    if quant.format_for("attn.qkv") == model.activation_dtype:
                        ignored.extend(
                            f"model.layers.{layer_id}.self_attn.{port}"
                            for port in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")
                        )
                    if quant.format_for("indexer.wq") == model.activation_dtype:
                        ignored.extend(
                            f"model.layers.{layer_id}.self_attn.indexer.{port}"
                            for port in ("index_qk_proj", "wq", "wk")
                        )
                if layer.num_shared_experts > 0 and quant.format_for("shared_expert") == model.activation_dtype:
                    ignored.extend(
                        f"model.layers.{layer_id}.mlp.{prefix}.{port}"
                        for prefix in ("shared_expert", "shared_experts")
                        for port in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
                    )
            instantiated_checkpoint = replace(checkpoint, ignored_modules=tuple(dict.fromkeys(ignored, True)))
        plan = instantiate_runtime_quant_plan(
            model, instantiated_checkpoint, hardware, parallel, options, role=role, phase=phase,
        )
        if instantiated_checkpoint == checkpoint:
            return plan
        return RuntimeQuantPlan(
            checkpoint_digest=checkpoint.digest(), stack_id=plan.stack_id,
            port_abis=plan.port_abis, packed_groups=plan.packed_groups, kv_cache_abi=plan.kv_cache_abi,
            index_cache_abi=plan.index_cache_abi, recurrent_state_abi=plan.recurrent_state_abi,
            prepared_weights=plan.prepared_weights, provenance=plan.provenance,
            dispositions=(*plan.dispositions, ("kda_projection_precision", "applied", "scaled_model_float_roles")),
        )

    def select_lowering_plan(
        self,
        model: ModelSpec,
        quant_plan: RuntimeQuantPlan,
        hardware: Hardware,
        parallel: ParallelSpec,
        options: ResolvedStackOptions,
    ) -> StackLoweringPlan:
        _ensure_supported_domain(model)
        hw = _ensure_supported_hardware(hardware)
        if options.track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_invalid:{options.track!r}")
        eff: JsonObject = {**{k: project_json(v) for k, v in options.requested_mechanisms if k in {"enable_npugraph_ex", "enable_super_kernel"}}, **{key: project_json(value) for key, value in options.effective_mechanisms}}
        opt_mode_raw = str(eff.get("optimization_mode") or ("modeling" if options.track == "target" else "simulation")).strip().lower()
        if opt_mode_raw not in STACK_OPTIMIZATION_MODES:
            raise ModelingError(f"optimization_mode_invalid:{opt_mode_raw!r}")
        opt_mode = stack_label(opt_mode_raw, STACK_OPTIMIZATION_MODES, "optimization_mode")
        role_norm = str(eff.get("role") or "colocated").strip().lower()
        explicit_phase = str(eff.get("phase") or "").strip().lower()
        if explicit_phase in {"prefill", "decode", "mixed"}:
            phase_hint = explicit_phase
        else:
            abi_phases = (
                *(a.phase for a in quant_plan.kv_cache_abi[:1]),
                *(a.phase for a in quant_plan.recurrent_state_abi[:1]),
                *(a.phase for a in quant_plan.index_cache_abi[:1]),
            )
            abi_phase = next((str(p).strip().lower() for p in abi_phases if str(p).strip()), "")
            phase_hint = (
                abi_phase if abi_phase in {"prefill", "decode", "mixed"}
                else ("prefill" if role_norm == "pd_prefill" else "decode")
            )

        # Strict canonical StackTrack gate (C-1 / S2-W2-01): synthesis unlocks ONLY on target+modeling.
        allows_target_synthesis = (options.track == "target" and opt_mode == "modeling")
        if allows_target_synthesis:
            allowed_tracks = _MODELING_REWRITE_TRACKS
            allowed_readiness = _MODELING_READINESS
            allowed_fw = _ALL_FRAMEWORK_REWRITES
        else:
            allowed_tracks = _SIMULATION_REWRITE_TRACKS
            include_pr = options.track in {"proposed", "target"}
            allowed_readiness = (
                frozenset({"shipping", "proposed_pr"}) if include_pr else frozenset({"shipping"})
            )
            allowed_fw = ()

        recipe_bindings, lowering_passes, binding_origins, manifest_hits = _select_recipe_bindings(
            model, track=options.track, hw=hw, parallel=parallel,
            quant_plan=quant_plan, eff_opts=eff, phase=phase_hint,
            collective_policy=options.collective_policy,
        )
        track_spec = StackTrackSpec(
            stack_id=VLLM_ASCEND_STACK_ID,
            track=options.track,
            optimization_mode=opt_mode,
            active_bindings=manifest_hits,
            allowed_readiness=allowed_readiness,
            allows_target_synthesis=allows_target_synthesis,
        )

        spec_method = str(eff.get("spec_method") or "")
        spec_k = _option_int(eff, "speculative_k", options.speculative.value.draft_len if options.speculative.present else 0)
        draft_invocations = draft_invocation_count_for_method(spec_method, spec_k)

        eff_mamba = eff.get("mamba_cache_mode")
        rec_policy = resolve_recover_ssm_policy(
            model, track=options.track, parallel=parallel, spec_method=spec_method,
            proposal_count=spec_k, opt_in_replayssm=bool(eff.get("recoverssm_enabled", False)),
            enable_prefix_caching=bool(eff.get("enable_prefix_caching", False)),
            mamba_cache_mode=(
                Slot.of(eff_mamba.strip().lower())
                if isinstance(eff_mamba, str) and eff_mamba.strip()
                else EMPTY_SLOT
            ),
            kv_transfer_config=parse_recover_ssm_kv_transfer(eff.get("kv_transfer_config")),
            active_bindings=manifest_hits,
        )
        rec_keys = tuple(
            abi.producer_key for abi in quant_plan.recurrent_state_abi
            if abi.component_role == "recurrent_state"
        )
        post_accept_commits = build_post_accept_commits(
            rec_policy, recurrent_abi_keys=rec_keys, accepted_prefix=max(1, spec_k) if spec_k > 0 else 0,
        )

        pd_transfer: Slot[PdKvTransferSpec] = EMPTY_SLOT
        if role_norm in _PD_ROLES:
            pd_transfer = Slot.of(_build_pd_kv_transfer_spec(
                quant_plan,
                hw=hw,
                mode_str=str(eff.get("pd_kv_transfer_mode") or "blocking"),
                transport_str=str(eff.get("pd_kv_transport") or "direct_d2d"),
                role_norm=role_norm,
                transfer_tokens=max(1, _option_int(eff, "prompt_tokens", 1)),
            ))

        scheduling = SchedulingContract(
            capture_bucket_rule=options.capture_rule,
            piecewise_split_points=_build_piecewise_split_points(model, options.capture_rule),
            stars_submit_policy=_build_stars_submit_policies(hardware, options.capture_rule, options.stream_policy),
            stream_overlap_policy=options.stream_policy,
            post_accept_commits=post_accept_commits,
            pd_kv_transfer=pd_transfer,
            chunked_prefill_enabled=bool(eff.get("chunked_prefill", True)),
            preemption_policy="recompute",
            async_scheduling=bool(eff.get("async_scheduling", False)),
            speculative_proposal_count=spec_k,
            draft_invocation_count=draft_invocations,
        )

        tensor_layouts: list[tuple[str, str, str]] = []
        seen_roles: set[str] = set()
        for coord, abi in quant_plan.port_abis:
            key_r = f"{coord[0]}.{coord[2]}"
            if key_r not in seen_roles:
                seen_roles.add(key_r)
                tensor_layouts.append((key_r, abi.weight_layout, abi.weight_dtype))
                if coord[0] == "target" and abi.activation_quant_mode == "static_per_tensor":
                    tensor_layouts.append(("static_act_quant", coord[2], "static_per_tensor"))
        for kv_abi in quant_plan.kv_cache_abi[:1]:
            tensor_layouts.append((f"kv.{kv_abi.component_role}", kv_abi.planes[0].layout, kv_abi.planes[0].dtype))

        return StackLoweringPlan(
            stack_id=VLLM_ASCEND_STACK_ID,
            track=options.track,
            recipe_bindings=recipe_bindings,
            lowering_passes=lowering_passes,
            allowed_rewrite_classes=allowed_readiness,
            allowed_rewrite_tracks=allowed_tracks,
            allowed_framework_rewrites=allowed_fw,
            scheduling=scheduling,
            tensor_layouts=tuple(tensor_layouts),
            binding_origins=binding_origins,
            collective_policy=options.collective_policy,
            track_spec=Slot.of(track_spec),
        )

    def plan_iteration(
        self,
        model: ModelSpec,
        state: IterationSchedulerState,
        options: ResolvedStackOptions,
        *,
        phase: str,
    ) -> IterationDecision:
        _ensure_supported_domain(model)
        if not state.ready_request_ids:
            if state.in_flight_completions:
                def completion_time(item: tuple[str, float]) -> float:
                    return item[1]

                next_req, until_ms = min(state.in_flight_completions, key=completion_time)
                return WaitForEvent(
                    reason="completion", until_ms=Slot.of(until_ms), event_id=f"completion:{next_req}",
                )
            return SchedulerDone(completed_requests=0, reason="all_requests_completed")

        prio_map = dict(state.request_priorities)
        prog_map = {rid: (ctx, rem) for rid, ctx, rem in state.request_progress}
        prefix_map = dict(state.prefix_hits)
        def priority_key(pair: tuple[int, str]) -> tuple[int, int]:
            index, request_id = pair
            priority = prio_map.get(request_id)
            return (0 if priority is None else priority), index

        ordered = sorted(enumerate(state.ready_request_ids), key=priority_key)

        spec_k = (
            _option_int(
                {key: project_json(value) for key, value in options.effective_mechanisms},
                "speculative_k", options.speculative.value.draft_len if options.speculative.present else 0,
            ) if phase == "decode" else 0
        )
        verify_stride = spec_k + 1
        token_budget = state.max_num_batched_tokens
        input_budget = (
            min(token_budget, state.max_num_input_tokens.value)
            if state.max_num_input_tokens.present
            else token_budget
        )

        views: list[RequestView] = []
        statuses: list[tuple[str, str]] = []
        used_tokens = 0
        used_input_tokens = 0
        for _, rid in ordered:
            if len(views) >= state.max_num_seqs or used_tokens >= token_budget:
                statuses.append((rid, "queued"))
                continue
            ctx, rem_prompt = prog_map.get(rid, (0, 0))
            remaining_budget = token_budget - used_tokens
            if rem_prompt > 0:
                prefill_budget = min(remaining_budget, input_budget - used_input_tokens)
                if prefill_budget <= 0 or (not state.chunked_prefill and rem_prompt > prefill_budget):
                    statuses.append((rid, "deferred_budget"))
                    continue
                q_len = min(rem_prompt, prefill_budget) if state.chunked_prefill else rem_prompt
                views.append(RequestView.create(
                    request_id=rid,
                    q_len=q_len,
                    context=ctx,
                    samples=(q_len >= rem_prompt),
                    phase="prefill",
                    prefix_tokens=prefix_map.get(rid, 0),
                    priority=prio_map.get(rid, 0),
                    draft_verify=False,
                    draft_prepare=False,
                    prompt_tokens=ctx + rem_prompt,
                    global_q_len=q_len,
                ))
                used_tokens += q_len
                used_input_tokens += q_len
                statuses.append((rid, "running_prefill"))
            else:
                if verify_stride > remaining_budget:
                    statuses.append((rid, "deferred_budget"))
                    continue
                # Emit q_len=1 + draft_proposal_tokens=spec_k (never 1+2*K double-count).
                views.append(RequestView.create(
                    request_id=rid,
                    q_len=1,
                    context=ctx,
                    samples=True,
                    phase="decode",
                    prefix_tokens=prefix_map.get(rid, 0),
                    priority=prio_map.get(rid, 0),
                    draft_verify=(spec_k > 0),
                    draft_prepare=(spec_k > 0),
                    draft_proposal_tokens=spec_k,
                    global_q_len=verify_stride,
                ))
                used_tokens += verify_stride
                statuses.append((rid, "running_decode"))

        if not views:
            return WaitForEvent(
                reason="grant_release", until_ms=Slot.of(state.now_ms), event_id="token_budget_exhausted",
            )

        # Capture padding belongs exclusively to prediction/frontend/iteration.py.
        return IterationPlan(
            requests=tuple(views),
            iteration=0,
            reason="scheduled",
            all_request_ids=tuple(state.ready_request_ids),
            request_statuses=tuple(statuses),
        )

    @property
    def launch_codec(self) -> Slot[LaunchConfigCodec]:
        return Slot.of(self._codec)


__all__ = [
    "Qwen4ExpLengthSyncDecision",
    "VllmAscendStackAdapter",
    "resolve_qwen4_exp_length_sync",
]
