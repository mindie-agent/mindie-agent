# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Resolve one immutable framework feature plan from weight and platform facts."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, get_args

from mindie_agent.sim.feature_mechanisms import (
    extract_model_capabilities,
    resolve_runtime_stack,
)
from mindie_agent.sim.ir.feature_plan import (
    CanonicalPassId,
    CaptureModeV5,
    DiffusionFeatureConfig,
    EplbMode,
    FeatureSourceLayer,
    FeatureTrack,
    FineGrainedTpConfig,
    ForceEplbMode,
    FusionPassFeatureConfig,
    GraphCaptureFeatureConfig,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    QuantAllReduceDtype,
    ResolvedFeaturePlan,
    ResolvedFeatureState,
    ServingAndOffloadFeatureConfig,
    SpeculativeRecurrentFeatureConfig,
)
from mindie_agent.sim.ir.hub_contracts import (
    CannAbiSnapshot,
    FeatureResolver,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    ResolvedWeightQuant,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.logical_graph import ParallelTopology
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import STACK_TRACKS, ManifestBinding


@dataclass(frozen=True, slots=True)
class FeatureRequestOptions:
    """Ingress-owned controls, with launch environment values below explicit options."""

    feature_track: FeatureTrack | None = None
    optimizations: frozenset[str] = frozenset()
    exclude_optimizations: frozenset[str] = frozenset()
    sp: bool | None = None
    env_enable_flashcomm1: bool | None = None
    enable_mlapo: bool | None = None
    env_enable_mlapo: bool | None = None
    enable_fused_mc2: Literal[0, 1, 2, 3] | None = None
    env_enable_fused_mc2: Literal[0, 1, 2, 3] | None = None
    multistream_overlap_shared_expert: bool | None = None
    mc2_comm_alg: Literal["default", "hierarchy", "fullmesh_v2"] = "default"
    graph_capture_mode: CaptureModeV5 | None = None
    capture_buckets: tuple[int, ...] = ()
    enable_torch_compile: bool | None = None
    enable_npugraph_ex: bool | None = None
    breakable_cudagraph: bool = False
    enable_dbo: bool | None = None
    finegrained_tp: FineGrainedTpConfig = FineGrainedTpConfig()
    quantized_allreduce_dtype: QuantAllReduceDtype | None = None
    quantized_allreduce_min_numel: int = 0
    enable_shared_expert_dp: bool = False
    eplb_mode: EplbMode = "off"
    force_eplb_mode: ForceEplbMode = "off"
    lora: bool = False
    direct_reload: bool = False
    elastic_ep: bool = False
    sharded_shared_weights: bool = False
    enable_prefix_caching: bool | None = None
    sparse_kv_offload: bool | None = None
    enable_kv_nz: bool | None = None
    serving: ServingAndOffloadFeatureConfig = ServingAndOffloadFeatureConfig()
    speculative: SpeculativeRecurrentFeatureConfig = SpeculativeRecurrentFeatureConfig()
    recover_ssm_enabled: bool | None = None
    wy_cube_speculative_verify: bool | None = None
    diffusion: DiffusionFeatureConfig | None = None
    allow_rejected_plan: bool = False


_DEFAULT_REQUEST = FeatureRequestOptions()
_DEFAULT_TOPOLOGY = ParallelTopology(1, 1, 1, 1, False)

_CAPTURE = "aclgraph_decode_capture"
_SP = "sequence_parallel"
_MLAPO = "mla_prolog_fusion"
_MC2 = "cann_megamoe_fusion"
_MSO = "shared_expert_multistream_overlap"
_QAR = "quantized_allreduce"
_RECOVER = "kda_recoverssm_shipping"
_COMPILE = "torch_compile_support"
_FUSION_FEATURES = {
    "add_rmsnorm_quant_fusion": "add_rmsnorm_quant",
    "unit_offset_rmsnorm_fusion": "unit_offset_rmsnorm",
    "fp32_residual_norm_fusion": "fp32_residual_norm",
    "qkv_norm_rope_fusion": "qkv_norm_rope",
    "attn_res_prefix_fusion": "attn_res_prefix",
    "kda_in_kernel_l2norm": "kda_in_kernel_l2norm",
    "gdn_projection_multistream_overlap": "gdn_projection_multistream_overlap",
    "activation_quant_fusion": "activation_quant",
    "gmm_swiglu_quant_fusion": "gmm_swiglu_quant",
    "moe_tail_residual_fusion": "moe_tail_residual",
    "tp_mc2_overlap": "tp_mc2_overlap",
    "indexer_online_ub_topk": "indexer_online_ub_topk",
    "mqsmla_dsl_544_320": "mqsmla_dsl_544_320",
    "csa2_indexer_epilogue_fusion": "csa2_indexer_epilogue",
}
_PARALLEL_FEATURES = frozenset({
    "pcp_o_proj_weight_sharding", "pcp_decode_request_sharding", "pcp_w8a8_quantized_allgather",
    "dsv41_pcp_c2_ring_gather", "kda_pcp_head_sharding", "universal_dcp_query_gather",
    "sfa_dcp_sharded_indexer",
})
_COMPILE_PASSES = frozenset({"tp_mc2_overlap"})
_MX_DTYPES = frozenset({"mxfp4", "mxfp8", "fp4_e2m1", "fp8_e4m3fn", "fp8_e5m2", "mx_fp4", "mx_fp8"})


def _explicit_requests(request: FeatureRequestOptions, topology: ParallelTopology) -> dict[str, bool | None]:
    spec, serving = request.speculative, request.serving
    sp_request = request.sp if request.sp is not None else request.env_enable_flashcomm1
    mla_request = request.enable_mlapo if request.enable_mlapo is not None else request.env_enable_mlapo
    mc2_request = request.enable_fused_mc2 if request.enable_fused_mc2 is not None else request.env_enable_fused_mc2
    explicit = {
        _SP: sp_request if sp_request is not None else (True if topology.sp else None),
        _MLAPO: mla_request,
        _MC2: mc2_request != 0 if mc2_request is not None else None,
        _MSO: request.multistream_overlap_shared_expert,
        _CAPTURE: request.graph_capture_mode != "NONE" if request.graph_capture_mode else None,
        _COMPILE: request.enable_torch_compile,
        _QAR: request.quantized_allreduce_dtype != "none" if request.quantized_allreduce_dtype else None,
        _RECOVER: request.recover_ssm_enabled if request.recover_ssm_enabled is not None else spec.recover_ssm_enabled or None,
        "wy_cube_speculative_verify": request.wy_cube_speculative_verify if request.wy_cube_speculative_verify is not None else spec.wy_cube_speculative_verify or None,
        "enable_dbo": request.enable_dbo if request.enable_dbo is not None else serving.enable_dbo or None,
        "enable_prefix_caching": request.enable_prefix_caching if request.enable_prefix_caching is not None else serving.enable_prefix_caching or None,
        "sparse_kv_offload": request.sparse_kv_offload if request.sparse_kv_offload is not None else serving.sparse_kv_offload or None,
        "enable_kv_nz": request.enable_kv_nz if request.enable_kv_nz is not None else serving.enable_kv_nz or None,
        "local_projection_tp": request.finegrained_tp.any_active or None,
        "eplb": request.eplb_mode != "off" or None,
        "force_eplb": request.force_eplb_mode != "off" or None,
        "decode_context_parallel": topology.dcp > 1 or None,
        "prefill_context_parallel": topology.pcp > 1 or None,
        "enable_npugraph_ex": request.enable_npugraph_ex,
    }
    for feature in sorted(request.optimizations):
        if explicit.get(feature) is False:
            raise ModelingError(f"conflicting_feature_request:{feature}")
        explicit[feature] = True
    conflicts = {key for key in request.exclude_optimizations if explicit.get(key)}
    if conflicts:
        raise ModelingError(f"conflicting_feature_request:{min(conflicts)}")
    return explicit


@dataclass(frozen=True, slots=True)
class _FeatureFacts:
    capabilities: Mapping[str, bool | int | str]
    activation: frozenset[str]
    attention_weights: frozenset[str]


def _feature_facts(
    model: ModelSpec | None,
    arch: str,
    topology: ParallelTopology,
    weight_quant: ResolvedWeightQuant | ResolvedCheckpointQuant,
    request: FeatureRequestOptions,
    sp_enabled: bool,
) -> _FeatureFacts:
    activation = {row.activation_dtype.lower() for row in weight_quant.layer_bindings}
    attention_weights = {dtype.lower() for row in weight_quant.layer_bindings for dtype in (row.attn_qkv_weight, row.attn_o_weight)}
    expert_weights = {row.ffn_routed_weight.lower() for row in weight_quant.layer_bindings}
    caps = extract_model_capabilities(
        model, arch=arch, parallel=ParallelSpec(tp=topology.tp, dp=topology.dp, ep=topology.ep, pp=topology.pp,
                              pcp=topology.pcp, cp=topology.dcp),
        speculative_k=request.speculative.num_speculative_tokens,
        sp_enabled=sp_enabled,
    )
    caps.update(
        has_quant_activation=bool(activation - {"bf16", "bfloat16", "fp16", "float16", "fp32"}),
        has_mxfp_weights=bool((attention_weights | expert_weights) & _MX_DTYPES),
        has_fp4_or_w4a8_experts=bool(expert_weights & {"int4", "w4a8", "mxfp4", "fp4_e2m1"}),
        has_w4a8_experts=bool(expert_weights & {"int4", "w4a8"}),
    )
    if model is not None:
        caps["has_mla"] = caps["has_mla"] or model.mla is not None or model.attention == "mla"
        for kind in ("gqa", "gdn", "kda"):
            caps[f"has_{kind}"] = caps[f"has_{kind}"] or model.attention == kind
    return _FeatureFacts(caps, frozenset(activation), frozenset(attention_weights))


def _initial_states(
    explicit: Mapping[str, bool | None],
    active_bindings: Mapping[str, ManifestBinding],
    exclusions: frozenset[str],
) -> dict[str, ResolvedFeatureState]:
    states: dict[str, ResolvedFeatureState] = {}
    for feature in sorted(set(explicit) | set(active_bindings) | exclusions):
        binding = active_bindings.get(feature)
        value = explicit.get(feature)
        if feature in exclusions:
            enabled, source = False, "exclude_optimizations"
        elif value is not None:
            enabled, source = value, "explicit_caller"
        elif binding is not None:
            enabled, source = True, "stack_policy"
        else:
            enabled, source = False, "stack_default"
        states[feature] = ResolvedFeatureState(
            feature, "enabled" if enabled else "disabled", source, source,
            binding.state if binding else "runtime_knob", upstream_ref=binding.ref if binding else "",
        )
    return states


def _enabled(states: Mapping[str, ResolvedFeatureState], feature: str) -> bool:
    return feature in states and states[feature].state == "enabled"


def _mc2_supported(
    mode: Literal[0, 1, 2, 3],
    arch: str,
    ep: int,
    model: ModelSpec | None,
    activation: frozenset[str],
    request: FeatureRequestOptions,
) -> bool:
    if request.mc2_comm_alg == "hierarchy" or request.lora or request.direct_reload:
        return False
    if mode == 1:
        return arch == "A3" and 1 < ep <= 32
    geometry = (
        model is not None and model.num_experts > 0 and model.num_experts % ep == 0
        and 1 <= model.top_k <= 16 and model.moe_intermediate_size > 0
        and model.hidden_size % 32 == model.moe_intermediate_size % 32 == 0
    )
    if not geometry or not 1 < ep <= 64:
        return False
    if mode == 2:
        return arch in {"A3", "A5"}
    mx_mode = (arch == "A3" and "int8" in activation) or (arch == "A5" and bool(activation & _MX_DTYPES))
    return (
        mode == 3 and mx_mode and not request.sharded_shared_weights
        and model is not None and not dict(model.catalog_facts).get("latent_moe", False)
    )


def _apply_constraints(
    states: dict[str, ResolvedFeatureState],
    explicit: Mapping[str, bool | None],
    model: ModelSpec | None,
    topology: ParallelTopology,
    request: FeatureRequestOptions,
    facts: _FeatureFacts,
    symbols: frozenset[str],
    arch: str,
    policy: StackBindingPolicy,
    eager: bool,
    mode: Literal[0, 1, 2, 3],
) -> CaptureModeV5:
    tp, dp, ep, pp, pcp, dcp = topology.tp, topology.dp, topology.ep, topology.pp, topology.pcp, topology.dcp
    spec, serving = request.speculative, request.serving
    caps = facts.capabilities
    stack, phase, role = policy.stack_id, policy.phase, policy.role

    def on(feature: str) -> bool:
        return _enabled(states, feature)

    def reject(feature: str, reason: str, source: FeatureSourceLayer = "mutual_exclusion") -> None:
        state = states[feature]
        states[feature] = replace(
            state, state="rejected" if explicit.get(feature) else "disabled", reason=reason, source_layer=source,
        )

    is_moe, is_mla = caps["has_moe"], caps["has_mla"]
    is_sparse = caps["has_mla_indexer"]
    if on("enable_dbo") and stack == "vllm-ascend":
        reject("enable_dbo", "MX-01:dbo_unsupported_on_vllm_ascend")
    if on(_SP) and on(_QAR):
        reject(_QAR, "MX-02:sp_conflicts_with_quantized_allreduce")
    dense_sp = model is not None and dict(model.catalog_facts).get("allow_dense_sp", False)
    if on(_SP) and not (tp > 1 and pp == 1 and ((is_moe and ep > 1) or dense_sp)):
        reject(_SP, "MX-03:flashcomm1_topology_or_model")
    if on(_MC2) and on(_MSO):
        reject(_MSO, "MX-04:fused_mc2_conflicts_with_mso")
    if on(_MC2) and not _mc2_supported(mode, arch, ep, model, facts.activation, request):
        reject(_MC2, "MX-05:fused_mc2_arch_mode_or_geometry")
    if on(_MLAPO):
        a5_dtypes = {"bf16", "bfloat16", "int8", "w8a8", "mxfp8", "mx_fp8", "fp8_e4m3fn"}
        allowed = (arch == "A5" and facts.attention_weights <= a5_dtypes) or (
            role == "pd_decode" and arch in {"A2", "A3"} and facts.attention_weights <= {"int8", "w8a8"}
        )
        unabsorbed = phase != "decode" and model is not None and dict(model.catalog_facts).get("unabsorbed_mla_prefill", False)
        if not (is_mla and allowed and facts.attention_weights and not caps["mla_qkv_a_gate_fused"]
                and not (is_sparse and dcp > 1) and not unabsorbed
                and not (model and model.is_standalone_draft)
                and symbols & {"aclnnMlaPrologV3WeightNz", "aclnnMlaPrologV4WeightNz"}):
            reject(_MLAPO, "MX-06:mla_prolog_role_dtype_or_abi", "hardware_abi_gate")
    capture_mode = request.graph_capture_mode or ("FULL_DECODE_ONLY" if on(_CAPTURE) else "NONE")
    if stack == "diffusion-native" and not eager and request.graph_capture_mode is None and _CAPTURE not in request.exclude_optimizations:
        capture_mode = "FULL"
    if eager and capture_mode != "NONE":
        reject(_CAPTURE, "MX-14:raw_eager_forbids_capture")
        capture_mode = "NONE"
    if capture_mode == "FULL_DECODE_ONLY" and model and dict(model.catalog_facts).get("fa3", False):
        reject(_CAPTURE, "MX-14:full_decode_only_unsupported_on_fa3")
        capture_mode = "NONE"
    if topology.kvpp_group_size > 1 and capture_mode not in {"NONE", "PIECEWISE"}:
        capture_mode = "PIECEWISE"
    connector = serving.kv_transfer_connector
    fine = request.finegrained_tp
    fine_sizes = (fine.oproj_tp, fine.mlp_tp, fine.lmhead_tp, fine.embedding_tp, fine.shared_expert_tp, fine.qkv_iproj_tp, fine.gproj_tp)
    if fine.any_active and on("local_projection_tp") and not (
        is_moe and tp == pcp == 1 and all(size > 0 and dp % size == 0 for size in fine_sizes)
        and role == "pd_decode" and capture_mode != "NONE" and serving.recompute_scheduler_enable
        and connector == "preempt_offload" and not (fine.shared_expert_tp > 1 and request.enable_shared_expert_dp)
    ):
        reject("local_projection_tp", "MX-07:finegrained_tp_topology_or_connector")
    if on("sparse_kv_offload") and not (
        arch in {"A2", "A3"} and role == "pd_decode" and pcp == dcp == pp == 1 and is_sparse
        and connector != "preempt_offload" and not caps["has_sfa_packed_fp8_kv"]
    ):
        reject("sparse_kv_offload", "MX-08:sparse_kv_offload_unavailable")
    offload = serving.offload_policy
    if dcp > 1 and (caps["has_gqa"] or topology.kvpp_group_size > 1 or (model and model.engram is not None)
                    or on("dsv41_pcp_c2_ring_gather")):
        reject("decode_context_parallel", "MX-09:dcp_model_or_topology")
    if pcp > 1 and caps["has_gdn"]:
        reject("prefill_context_parallel", "MX-09:pcp_unsupported_on_gdn")
    if on(_RECOVER) and not (
        spec.num_speculative_tokens > 0 and pp == dcp == 1
        and ((caps["has_gdn"] and pcp == 1)
             or (caps["has_kda"] and (not caps["has_dspark_draft"] or spec.method == "dspark")))
    ):
        reject(_RECOVER, "MX-10:recover_ssm_method_or_topology")
    if on("wy_cube_speculative_verify") and not on(_RECOVER):
        reject("wy_cube_speculative_verify", "MX-10:wy_cube_requires_recover_ssm")
    if on("force_eplb") and request.force_eplb_mode == "sp_mc2" and not (on(_SP) and ep >= tp and ep % tp == 0 and dcp == 1):
        reject("force_eplb", "MX-11:force_eplb_requires_aligned_sp_mc2")
    if on("eplb") and (not is_moe or ep <= 1 or offload.engram_cpu_offload or offload.expert_ddr_ratio > 0 or request.elastic_ep):
        reject("eplb", "MX-12:eplb_model_topology_or_offload")
    qar_dtype = _allreduce_dtype(request, arch)
    qar_min = request.quantized_allreduce_min_numel
    if on(_QAR) and not (
        (qar_dtype == "int8" and ((arch == "A2" and 2 <= tp <= 8) or (arch == "A5" and qar_min > 0)))
        or (qar_dtype == "mxfp8" and arch == "A5" and tp in {1, 2, 4, 8})
    ):
        reject(_QAR, "MX-13:quantized_allreduce_arch_or_tp")
    if eager and on(_COMPILE):
        reject(_COMPILE, "MX-14:raw_eager_forbids_compile")
    if request.enable_torch_compile is False or eager:
        for feature in _COMPILE_PASSES:
            if on(feature):
                reject(feature, "MX-14:compile_disabled")
    if request.breakable_cudagraph and on("enable_npugraph_ex"):
        states["enable_npugraph_ex"] = replace(states["enable_npugraph_ex"], state="disabled", reason="MX-14:breakable_cudagraph", source_layer="mutual_exclusion")
    if on("enable_kv_nz") and not (is_mla and not is_sparse and role == "pd_decode"):
        reject("enable_kv_nz", "MX-15:kv_nz_requires_pd_decode_mla")
    return capture_mode


def _allreduce_dtype(request: FeatureRequestOptions, arch: str) -> QuantAllReduceDtype:
    return request.quantized_allreduce_dtype or ("mxfp8" if arch == "A5" else "int8")


def _build_plan(
    policy: StackBindingPolicy,
    track: FeatureTrack,
    topology: ParallelTopology,
    arch: str,
    request: FeatureRequestOptions,
    facts: _FeatureFacts,
    states: Mapping[str, ResolvedFeatureState],
    bindings: tuple[ManifestBinding, ...],
    capture_mode: CaptureModeV5,
    eager: bool,
    mode: Literal[0, 1, 2, 3],
) -> ResolvedFeaturePlan:
    spec, serving, fine = request.speculative, request.serving, request.finegrained_tp
    caps = facts.capabilities
    qar_dtype, qar_min = _allreduce_dtype(request, arch), request.quantized_allreduce_min_numel
    tp = topology.tp

    def on(feature: str) -> bool:
        return _enabled(states, feature)

    rejected = tuple(state for state in states.values() if state.state == "rejected")
    if rejected and not request.allow_rejected_plan:
        raise ModelingError(", ".join(f"{state.feature_id}:{state.reason}" for state in rejected))
    buckets = request.capture_buckets
    if on(_SP):
        buckets = tuple(sorted({(bucket + tp - 1) // tp * tp for bucket in buckets}))
    fusion_options = {field: on(feature) for feature, field in _FUSION_FEATURES.items()}
    passes = get_args(CanonicalPassId)
    active_passes = tuple(sorted({dict(binding.options).get("canonical_pass_id", binding.lowering_pass_id)
                                 for binding in bindings if on(binding.mechanism_id)} & set(passes)))
    diffusion = request.diffusion or (DiffusionFeatureConfig() if policy.stack_id == "diffusion-native" else None)
    return ResolvedFeaturePlan(
        policy.stack_id, track, policy.phase, policy.role, tuple(states.values()),
        GraphCaptureFeatureConfig(
            capture_mode=capture_mode, enable_torch_compile=on(_COMPILE),
            enable_npugraph_ex=on("enable_npugraph_ex"), breakable_cudagraph=request.breakable_cudagraph,
            capture_buckets=buckets, raw_eager_baseline=eager,
        ),
        ParallelShardingFeatureConfig(
            sp_enabled=on(_SP), finegrained_tp=fine if on("local_projection_tp") else FineGrainedTpConfig(),
            quantized_allreduce_dtype=qar_dtype if on(_QAR) else "none",
            quantized_allreduce_min_numel=(qar_min or (32 * 1024**2 if qar_dtype == "mxfp8" else 0)) if on(_QAR) else 0,
            **{feature: on(feature) for feature in _PARALLEL_FEATURES},
        ),
        MoeRoutingFeatureConfig(
            enable_fused_mc2=mode if on(_MC2) else 0, mc2_comm_alg=request.mc2_comm_alg,
            multistream_overlap_shared_expert=on(_MSO), enable_shared_expert_dp=request.enable_shared_expert_dp,
            force_eplb_mode=request.force_eplb_mode if on("force_eplb") else "off",
            eplb_mode=request.eplb_mode if on("eplb") else "off",
        ),
        FusionPassFeatureConfig(
            resource_fusion=not eager, mla_prolog_enabled=on(_MLAPO),
            mhc_boundary_mode="pr" if on("mhc_boundary_fusion_overlap") and caps["has_mhc_sinkhorn"] else "none",
            low_rank_hc_aux_overlap=on("mhc_boundary_fusion_overlap") and caps["has_low_rank_hc"],
            gdn_prefill_chunk_size=32 if on("gdn_chunk32_prefill") else 64,
            recurrent_decode_native_kda=on("recurrent_decode_native_kernels") and caps["has_kda"],
            recurrent_decode_native_gdn=on("recurrent_decode_native_kernels") and caps["has_gdn"],
            enabled_passes=active_passes, **fusion_options,
        ),
        replace(spec, recover_ssm_enabled=on(_RECOVER), wy_cube_speculative_verify=on("wy_cube_speculative_verify"),
                mamba_cache_mode="align" if (on("enable_prefix_caching") or spec.mamba_cache_mode == "align") else spec.mamba_cache_mode),
        replace(serving, enable_prefix_caching=on("enable_prefix_caching"), enable_dbo=on("enable_dbo"),
                sparse_kv_offload=on("sparse_kv_offload"), enable_kv_nz=on("enable_kv_nz"),
                async_scheduling=serving.async_scheduling or (on("eplb") and request.eplb_mode == "dynamic")),
        diffusion,
        resolved_abi_pins=tuple((key, abi) for key, abi in policy.stack_bindings
                                if not eager and key not in request.exclude_optimizations and abi not in request.exclude_optimizations),
    )


class FeatureMechanismResolver(FeatureResolver):
    """Resolve caller, exclusion and stack policy before checking joint legality."""

    @staticmethod
    def select_manifest_bindings(
        bindings: tuple[ManifestBinding, ...],
        *,
        track: FeatureTrack,
        arch: str,
        phase: str | None,
        capabilities: Mapping[str, bool | int | str],
    ) -> tuple[ManifestBinding, ...]:
        """Select applicable bindings in manifest order, retaining distinct v2 binding IDs."""
        if track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_invalid:{track!r}:expected={sorted(STACK_TRACKS)}")
        if track == "eager":
            return ()
        allowed = {"merged"} if track == "shipping" else {"merged", "unmerged_pr"}
        matched: dict[str | tuple[str, str], ManifestBinding] = {}
        for binding in bindings:
            if binding.state in allowed and binding.matches("", arch, phase=phase, capabilities=capabilities):
                key = dict(binding.options).get("binding_id", (binding.mechanism_id, binding.state))
                matched.setdefault(key, binding)
        return tuple(matched.values())

    def resolve(
        self,
        *,
        hw: ResolvedHardwareEnv,
        weight_quant: ResolvedWeightQuant | ResolvedCheckpointQuant,
        abi_snapshot: CannAbiSnapshot,
        stack_policy: StackBindingPolicy,
        request: FeatureRequestOptions = _DEFAULT_REQUEST,
        model: ModelSpec | None = None,
        topology: ParallelTopology = _DEFAULT_TOPOLOGY,
    ) -> ResolvedFeaturePlan:
        stack = stack_policy.stack_id
        track = request.feature_track or {"raw-eager": "eager", "ideal-target": "target"}.get(stack, "shipping")
        eager = stack == "raw-eager" or track == "eager"
        arch = hw.soc_arch
        explicit = _explicit_requests(request, topology)
        facts = _feature_facts(model, arch, topology, weight_quant, request, bool(explicit[_SP]))
        bindings = ()
        if stack == "vllm-ascend" and not eager:
            bindings = self.select_manifest_bindings(
                resolve_runtime_stack(stack).bindings,
                track=track, arch=arch, phase=stack_policy.phase, capabilities=facts.capabilities,
            )
        active_bindings = {binding.mechanism_id: binding for binding in bindings}
        states = _initial_states(explicit, active_bindings, request.exclude_optimizations)
        mode = request.enable_fused_mc2 if request.enable_fused_mc2 is not None else request.env_enable_fused_mc2
        if mode is None:
            binding = active_bindings.get(_MC2)
            mode = dict(binding.options).get("enable_fused_mc2", 2) if binding else 2
        symbols = abi_snapshot.available_symbols if abi_snapshot.soc_arch == arch else frozenset()
        capture_mode = _apply_constraints(states, explicit, model, topology, request, facts, symbols, arch,
                                          stack_policy, eager, mode)
        return _build_plan(stack_policy, track, topology, arch, request, facts, states, bindings, capture_mode, eager, mode)
