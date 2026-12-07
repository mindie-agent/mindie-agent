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

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, TypeGuard, TypeVar, get_args

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.sim.feature_mechanisms import (
    extract_model_capabilities,
    resolve_runtime_stack,
)
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    ResolvedWeightQuant,
    canonical_sha256,
)
from mindie_agent.sim.ir.domain_types import AbiPinBinding
from mindie_agent.sim.ir.feature_plan import (
    CanonicalPassId,
    CaptureBoundaryPolicy,
    CaptureBucketSet,
    CoreCaptureMode,
    DiffusionExecutionPolicy,
    DiffusionFeatureConfig,
    EngineFeatureEssenceIR,
    EplbMode,
    ExpertPlacementPolicy,
    FeatureSourceLayer,
    FeatureTrack,
    ForceEplbMode,
    FusionPassFeatureConfig,
    FusionPassPolicy,
    GraphCaptureFeatureConfig,
    KvCacheExecutionPolicy,
    MoeRoutingFeatureConfig,
    ParallelShardingFeatureConfig,
    PhysicalTensorLayoutPolicy,
    QuantAllReduceDtype,
    QuantizedCommPolicy,
    ResolvedFeaturePlan,
    ResolvedFeatureState,
    SequenceParallelPolicy,
    ServingAndOffloadFeatureConfig,
    SpeculativeExecutionPolicy,
    SpeculativeRecurrentFeatureConfig,
    StreamConcurrencyPolicy,
)
from mindie_agent.sim.ir.hub_contracts import (
    CannAbiSnapshot,
    FeatureResolver,
    ResolvedCheckpointQuant,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.logical_graph import ParallelTopology, routed_activation_dtype
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.stack import (
    STACK_TRACKS,
    ManifestBinding,
    StackRuntimePolicy,
    stack_runtime_policy,
)


@dataclass(frozen=True, slots=True)
class FeatureRequestOptions:
    """Ingress-owned controls, with launch environment values below explicit options."""

    feature_track: Override[FeatureTrack] = Override()
    optimizations: frozenset[str] = frozenset()
    exclude_optimizations: frozenset[str] = frozenset()
    sp: Override[bool] = Override()
    env_enable_flashcomm1: Override[bool] = Override()
    enable_mlapo: Override[bool] = Override()
    env_enable_mlapo: Override[bool] = Override()
    enable_fused_mc2: Override[Literal[0, 1, 2, 3]] = Override()
    env_enable_fused_mc2: Override[Literal[0, 1, 2, 3]] = Override()
    multistream_overlap_shared_expert: Override[bool] = Override()
    mc2_comm_alg: Literal["default", "hierarchy", "fullmesh_v2"] = "default"
    graph_capture_mode: Override[str] = Override()
    capture_buckets: tuple[int, ...] = ()
    enable_torch_compile: Override[bool] = Override()
    enable_npugraph_ex: Override[bool] = Override()
    breakable_cudagraph: bool = False
    # Compatibility inputs for callers that still inspect rejected plans.
    dual_batch_overlap: Override[bool] = Override()
    linear_sharding: LinearShardingPlan = LinearShardingPlan()
    quantized_allreduce_dtype: Override[QuantAllReduceDtype] = Override()
    quantized_allreduce_min_numel: int = 0
    enable_shared_expert_dp: bool = False
    eplb_mode: EplbMode = "off"
    force_eplb_mode: ForceEplbMode = "off"
    lora: bool = False
    direct_reload: bool = False
    elastic_ep: bool = False
    sharded_shared_weights: bool = False
    enable_prefix_caching: Override[bool] = Override()
    sparse_kv_offload: Override[bool] = Override()
    enable_kv_nz: Override[bool] = Override()
    serving: ServingAndOffloadFeatureConfig = ServingAndOffloadFeatureConfig()
    speculative: SpeculativeRecurrentFeatureConfig = SpeculativeRecurrentFeatureConfig()
    recover_ssm_enabled: Override[bool] = Override()
    wy_cube_speculative_verify: Override[bool] = Override()
    diffusion: Override[DiffusionFeatureConfig] = Override()
    allow_rejected_plan: bool = False
    essence: Override[EngineFeatureEssenceIR] = Override()


_T = TypeVar("_T")
_MC2Mode = Literal[0, 1, 2, 3]
_CAPABILITY_PASSES: tuple[str, ...] = get_args(CanonicalPassId)
_CAPTURE_LABELS: Mapping[CoreCaptureMode, Literal["NONE", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE"]] = MappingProxyType({
    "eager": "NONE", "full": "FULL", "piecewise": "PIECEWISE", "mixed": "FULL_AND_PIECEWISE",
})


def _is_canonical_pass(value: str) -> TypeGuard[CanonicalPassId]:
    return value in _CAPABILITY_PASSES


def _prefer(primary: Override[_T], inherited: Override[_T]) -> Override[_T]:
    return primary if primary.specified else inherited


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
_FUSION_FEATURES = MappingProxyType({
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
})
_PARALLEL_FEATURES = frozenset({
    "pcp_o_proj_weight_sharding", "pcp_decode_request_sharding", "pcp_w8a8_quantized_allgather",
    "dsv41_pcp_c2_ring_gather", "kda_pcp_head_sharding", "universal_dcp_query_gather",
    "sfa_dcp_sharded_indexer",
})
_COMPILE_PASSES = frozenset({"tp_mc2_overlap"})
_MX_DTYPES = frozenset({"mxfp4", "mxfp8", "fp4_e2m1", "fp8_e4m3fn", "fp8_e5m2", "mx_fp4", "mx_fp8"})


@dataclass(frozen=True, slots=True)
class RationalErrorStep:
    gain: int
    addend: int
    denominator: int
    upper_bound: tuple[int, int]


@dataclass(frozen=True, slots=True)
class FeaturePredecessor:
    source: int
    target: int
    kind: Literal["data", "effect", "fifo", "arbitration", "credit"]
    lag: int = 0


@dataclass(frozen=True, slots=True)
class PackedNibbleWrite:
    before: int
    value: int
    high: bool
    after: int


_DeliveryKey = tuple[int, int, int, int]
_NIBBLE_BITS = 4
_NIBBLE_MASK = (1 << _NIBBLE_BITS) - 1
_BYTE_LIMIT = 1 << (2 * _NIBBLE_BITS)


@dataclass(frozen=True, slots=True)
class FeatureCompositionWitness:
    initial_bound: tuple[int, int] = (0, 1)
    grid: int = 1
    rational_steps: tuple[RationalErrorStep, ...] = ()
    expected_deliveries: tuple[_DeliveryKey, ...] = ()
    deliveries: tuple[_DeliveryKey, ...] = ()
    events: tuple[int, ...] = ()
    required_predecessors: tuple[FeaturePredecessor, ...] = ()
    predecessors: tuple[FeaturePredecessor, ...] = ()
    packed_byte: int = 0
    packed_writes: tuple[PackedNibbleWrite, ...] = ()

    def verify(self) -> tuple[int, int]:
        numerator, denominator = self.initial_bound
        grid = self.grid
        if min(grid, denominator) <= 0:
            raise ModelingError("feature_composition_requires_positive_grid_and_denominator")
        upper = -(-numerator * grid // denominator)
        for stage in self.rational_steps:
            next_num, next_den = stage.upper_bound
            if stage.gain < 0:
                raise ModelingError("feature_composition_negative_gain")
            if min(stage.denominator, next_den) <= 0:
                raise ModelingError("feature_composition_requires_positive_grid_and_denominator")
            if next_num * stage.denominator * denominator > (
                stage.gain * numerator + stage.addend * denominator
            ) * next_den:
                raise ModelingError("feature_composition_unscaled_step_exceeds_bound")
            upper = stage.gain * upper + stage.addend * grid
            grid *= stage.denominator
            numerator, denominator = next_num, next_den
        deliveries = Counter(self.expected_deliveries)
        if any(count != 1 for count in deliveries.values()) or deliveries != Counter(self.deliveries):
            raise ModelingError("feature_composition_delivery_count_mismatch")
        if Counter(self.predecessors) != Counter(self.required_predecessors):
            raise ModelingError("feature_composition_predecessor_inventory_mismatch")
        order = {event: index for index, event in enumerate(self.events)}
        if len(order) != len(self.events) or any(
            edge.source not in order or edge.target not in order or edge.lag < 0
            or (edge.lag == 0 and order[edge.source] >= order[edge.target])
            for edge in self.predecessors
        ):
            raise ModelingError("feature_composition_invalid_predecessor_order")
        packed = self.packed_byte
        if not 0 <= packed < _BYTE_LIMIT:
            raise ModelingError("feature_composition_invalid_packed_byte")
        for write in self.packed_writes:
            if not 0 <= write.value <= _NIBBLE_MASK:
                raise ModelingError("feature_composition_invalid_packed_nibble")
            shift = _NIBBLE_BITS if write.high else 0
            after = (packed & ~(_NIBBLE_MASK << shift)) | (write.value << shift)
            if write.before != packed or write.after != after:
                raise ModelingError("feature_composition_stale_packed_write")
            packed = after
        return upper, grid


@dataclass(frozen=True, slots=True, order=True)
class FeatureDiagnostic:
    severity: Literal[0, 1]
    rule: str
    operand: str
    candidate: str
    reason: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"severity": encode(self.severity), "rule": encode(self.rule),
                "operand": encode(self.operand), "candidate": encode(self.candidate),
                "reason": encode(self.reason)}


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedFeatureMechanisms(ResolvedFeaturePlan):
    """Retain the feature-plan identity used by existing plan digests."""

    diagnostics: tuple[FeatureDiagnostic, ...] = ()
    composition_bound: Slot[tuple[int, int]] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **ResolvedFeaturePlan.canonical_fields(self, encode),
            "composition_bound": encode(self.composition_bound),
            "diagnostics": encode(self.diagnostics),
        }


def resolve_force_eplb_mode(
    *, arch: str, has_moe: bool, sp_enabled: bool, tp: int, dp: int, ep: int, dcp: int,
) -> ForceEplbMode:
    """Bind the Force-EPLB caller supported by the expert communicator."""
    mode = _qualified_eplb_mode(arch, has_moe, sp_enabled, tp, dp, ep, dcp)
    if mode != "off":
        return mode
    raise ModelingError(f"force_eplb_requires_compatible_communicator:{arch}:tp={tp}:dp={dp}:ep={ep}:dcp={dcp}:sp={sp_enabled}")


def _qualified_eplb_mode(
    arch: str, moe: bool, sp: bool, tp: int, dp: int, ep: int, dcp: int,
) -> ForceEplbMode:
    if not moe or min(tp, dp) <= 0 or dcp != 1 or ep < 2 or (tp * dp) % ep:
        return "off"
    if arch.upper() == "A3" or (arch.upper() == "A2" and tp == 1 and dp == ep and not sp):
        return "dp_ep"
    if arch.upper() == "A5" and ep % tp == 0:
        if sp and tp > 1:
            return "sp_mc2"
        if dp == 1 and ep == tp:
            return "mc2_tp"
        if dp > 1:
            return "dp_ep"
    return "off"


def _capture_policy(request: FeatureRequestOptions) -> Override[CaptureBoundaryPolicy]:
    if request.essence.specified:
        return Override.of(request.essence.value.capture)
    if not request.graph_capture_mode.specified:
        return Override()
    raw_mode = request.graph_capture_mode.value
    mode = raw_mode.upper()
    if mode in {"NONE", "EAGER"}:
        return Override.of(CaptureBoundaryPolicy())
    if mode.startswith("FULL_DECODE_"):
        return Override.of(CaptureBoundaryPolicy(mode_by_phase=(("decode", "full"),)))
    modes: dict[str, CoreCaptureMode] = {
        "FULL": "full", "PIECEWISE": "piecewise", "FULL_AND_PIECEWISE": "mixed", "MIXED": "mixed",
    }
    if mode not in modes:
        raise ModelingError(f"invalid_graph_capture_mode:{raw_mode}")
    return Override.of(CaptureBoundaryPolicy(mode=modes[mode]))


def _capture_mode(capture: CaptureBoundaryPolicy, phase: str) -> CoreCaptureMode:
    phase_key = "denoise_step" if phase == "denoise" else phase
    return next((mode for key, mode in capture.mode_by_phase if key == phase_key), capture.mode)


class UnsupportedEnginePolicy(ModelingError):
    def __init__(self, gap: CapabilityGap) -> None:
        self.gap = gap
        super().__init__(f"{gap.code}:{gap.feature_or_knob}")


def _bind_typed_request(
    request: FeatureRequestOptions, topology: ParallelTopology, essence: EngineFeatureEssenceIR,
    capture: Override[CaptureBoundaryPolicy],
) -> tuple[FeatureRequestOptions, dict[str, Override[bool]]]:
    if essence.concurrency != StreamConcurrencyPolicy():
        raise UnsupportedEnginePolicy(CapabilityGap(
            gap_id="engine-policy:concurrency", code="SIM_FEATURE_POLICY_UNMODELED",
            gap_scope="simulation", stack_id="sim_core", stack_revision="",
            feature_or_knob="concurrency", reason="No typed execution binding is available for the requested policy.",
        ))
    if essence.tensor_layout != PhysicalTensorLayoutPolicy() and not essence.kv_cache.enable_kv_nz:
        raise UnsupportedEnginePolicy(CapabilityGap(
            gap_id="engine-policy:tensor_layout", code="SIM_FEATURE_POLICY_UNMODELED",
            gap_scope="simulation", stack_id="sim_core", stack_revision="",
            feature_or_knob="tensor_layout", reason="No typed execution binding is available for the requested policy.",
        ))
    if essence.quantized_comm != QuantizedCommPolicy():
        raise UnsupportedEnginePolicy(CapabilityGap(
            gap_id="engine-policy:quantized_comm", code="SIM_FEATURE_POLICY_UNMODELED",
            gap_scope="simulation", stack_id="sim_core", stack_revision="",
            feature_or_knob="quantized_comm", reason="No typed execution binding is available for the requested policy.",
        ))
    if essence.fusions != FusionPassPolicy():
        raise UnsupportedEnginePolicy(CapabilityGap(
            gap_id="engine-policy:fusions", code="SIM_FEATURE_POLICY_UNMODELED",
            gap_scope="simulation", stack_id="sim_core", stack_revision="",
            feature_or_knob="fusions", reason="No typed execution binding is available for the requested policy.",
        ))
    resolved = _bind_feature_controls(
        request, essence.speculative, essence.kv_cache, essence.diffusion,
        essence.capture, essence.expert_placement, essence.sequence_parallel,
    )
    explicit = _build_explicit_requests(
        resolved, topology, capture, scoped_sharding=Override.of(bool(essence.sharding.rules)),
    )
    return resolved, explicit


def _bind_feature_controls(
    request: FeatureRequestOptions, spec: SpeculativeExecutionPolicy, cache: KvCacheExecutionPolicy,
    diffusion: DiffusionExecutionPolicy, capture: CaptureBoundaryPolicy, experts: ExpertPlacementPolicy,
    sequence_parallel: SequenceParallelPolicy,
) -> FeatureRequestOptions:
    resolved_spec = replace(
        request.speculative,
        method="eagle3" if spec.method == "eagle" else spec.method,
        num_speculative_tokens=spec.num_speculative_tokens,
        recover_ssm_enabled=spec.recover_recurrent_state_enabled,
        wy_cube_speculative_verify=spec.cube_speculative_verify,
        use_eagle_block_drop=spec.use_eagle_block_drop,
        num_hash_lookahead_tokens=spec.num_hash_lookahead_tokens,
        mamba_cache_mode="align" if spec.recurrent_checkpoint_mode == "prefix_aligned_snapshot"
        else request.speculative.mamba_cache_mode,
    )
    resolved_diffusion = request.diffusion
    if diffusion.enabled:
        resolved_diffusion = Override.of(replace(
            resolved_diffusion.value_or(DiffusionFeatureConfig()),
            infer_steps=diffusion.infer_steps, ulysses_degree=diffusion.ulysses_degree,
            ring_degree=diffusion.ring_degree, cfg_parallel=diffusion.cfg_degree > 1,
            cfg_branches=diffusion.cfg_branches,
        ))
    return replace(
        request, speculative=resolved_spec, diffusion=resolved_diffusion,
        serving=replace(
            request.serving, enable_prefix_caching=cache.enable_prefix_caching, enable_kv_nz=cache.enable_kv_nz,
            recompute_scheduler_enable=cache.recompute_scheduler_enable, async_scheduling=cache.async_scheduling,
        ),
        enable_torch_compile=_prefer(request.enable_torch_compile, Override.of(capture.enable_compiler_fusion)),
        eplb_mode="dynamic" if experts.enable_dynamic_rebalance else request.eplb_mode,
        sp=request.sp if request.env_enable_flashcomm1.specified
        else _prefer(request.sp, Override.of(sequence_parallel.enabled)),
    )


_UNSET_SHARDING: Override[bool] = Override()


def _build_explicit_requests(
    request: FeatureRequestOptions, topology: ParallelTopology, capture: Override[CaptureBoundaryPolicy], *,
    scoped_sharding: Override[bool] = _UNSET_SHARDING,
) -> dict[str, Override[bool]]:
    spec, serving = request.speculative, request.serving
    sp_request = _prefer(request.sp, request.env_enable_flashcomm1)
    mc2_request = _prefer(request.enable_fused_mc2, request.env_enable_fused_mc2)
    explicit = {
        _SP: _prefer(sp_request, _when_enabled(topology.sp)),
        _MLAPO: _prefer(request.enable_mlapo, request.env_enable_mlapo),
        _MC2: Override.of(mc2_request.value != 0) if mc2_request.specified else Override(),
        _MSO: request.multistream_overlap_shared_expert,
        _CAPTURE: Override.of(_capture_active(capture.value)) if capture.specified else Override(),
        _COMPILE: request.enable_torch_compile,
        _QAR: Override.of(request.quantized_allreduce_dtype.value != "none")
        if request.quantized_allreduce_dtype.specified else Override(),
        _RECOVER: _prefer(request.recover_ssm_enabled, _when_enabled(spec.recover_ssm_enabled)),
        "wy_cube_speculative_verify": _prefer(
            request.wy_cube_speculative_verify, _when_enabled(spec.wy_cube_speculative_verify),
        ),
        "enable_prefix_caching": _prefer(request.enable_prefix_caching, _when_enabled(serving.enable_prefix_caching)),
        "sparse_kv_offload": _prefer(request.sparse_kv_offload, _when_enabled(serving.sparse_kv_offload)),
        "enable_kv_nz": _prefer(request.enable_kv_nz, _when_enabled(serving.enable_kv_nz)),
        "local_projection_tp": scoped_sharding,
        "eplb": _when_enabled(request.eplb_mode != "off"),
        "force_eplb": _when_enabled(request.force_eplb_mode != "off"),
        "decode_context_parallel": _when_enabled(topology.dcp > 1),
        "prefill_context_parallel": _when_enabled(topology.pcp > 1),
        "enable_npugraph_ex": request.enable_npugraph_ex,
    }
    for feature in sorted(request.optimizations):
        if explicit.get(feature) == Override.of(False):
            raise ModelingError(f"conflicting_feature_request:{feature}")
        explicit[feature] = Override.of(True)
    conflicts = {key for key in request.exclude_optimizations if _explicitly_enabled(explicit, key)}
    if conflicts:
        raise ModelingError(f"conflicting_feature_request:{min(conflicts)}")
    return explicit


def _when_enabled(enabled: bool) -> Override[bool]:
    return Override.of(True) if enabled else Override()


def _explicitly_enabled(explicit: Mapping[str, Override[bool]], feature: str) -> bool:
    return explicit.get(feature) == Override.of(True)


def _capture_active(capture: CaptureBoundaryPolicy) -> bool:
    return capture.mode != "eager" or any(mode != "eager" for _, mode in capture.mode_by_phase)


@dataclass(frozen=True, slots=True)
class _FeatureFacts:
    capabilities: Mapping[str, bool | int | str]
    routed_activation: frozenset[str]
    attention_weights: frozenset[str]


def _feature_facts(
    model: Slot[ModelSpec],
    arch: str,
    topology: ParallelTopology,
    weight_quant: ResolvedWeightQuant | ResolvedCheckpointQuant,
    request: FeatureRequestOptions,
    sp_enabled: bool,
) -> _FeatureFacts:
    activation = {row.activation_dtype.lower() for row in weight_quant.layer_bindings}
    routed_activation = {routed_activation_dtype(row).lower() for row in weight_quant.layer_bindings}
    attention_weights = {dtype.lower() for row in weight_quant.layer_bindings for dtype in (row.attn_qkv_weight, row.attn_o_weight)}
    expert_weights = {row.ffn_routed_weight.lower() for row in weight_quant.layer_bindings}
    caps = extract_model_capabilities(
        next(iter(model.entries), None), arch=arch, parallel=ParallelSpec(tp=topology.tp, dp=topology.dp, ep=topology.ep, pp=topology.pp,
                              pcp=topology.pcp, cp=Slot.of(topology.dcp)),
        speculative_k=request.speculative.num_speculative_tokens,
        sp_enabled=sp_enabled,
    )
    caps.update(
        has_quant_activation=bool((activation | routed_activation) - {"bf16", "bfloat16", "fp16", "float16", "fp32"}),
        has_mxfp_weights=bool((attention_weights | expert_weights) & _MX_DTYPES),
        has_fp4_or_w4a8_experts=bool(expert_weights & {"int4", "w4a8", "mxfp4", "fp4_e2m1"}),
        has_w4a8_experts=bool(expert_weights & {"int4", "w4a8"}),
    )
    if model.present:
        spec = model.value
        caps["has_mla"] = caps["has_mla"] or spec.mla.present or spec.attention == "mla"
        for kind in ("gqa", "gdn", "kda"):
            caps[f"has_{kind}"] = caps[f"has_{kind}"] or spec.attention == kind
    return _FeatureFacts(caps, frozenset(routed_activation), frozenset(attention_weights))


def _initial_states(
    explicit: Mapping[str, Override[bool]],
    active_bindings: Mapping[str, ManifestBinding],
    exclusions: frozenset[str],
) -> dict[str, ResolvedFeatureState]:
    states: dict[str, ResolvedFeatureState] = {}
    for feature in sorted(set(explicit) | set(active_bindings) | exclusions):
        binding = active_bindings.get(feature)
        value = explicit.get(feature, Override[bool]())
        source: FeatureSourceLayer
        if feature in exclusions:
            enabled, source = False, "exclude_optimizations"
        elif value.specified:
            enabled, source = value.value, "explicit_caller"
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
    model: Slot[ModelSpec],
    activation: frozenset[str],
    request: FeatureRequestOptions,
) -> bool:
    if request.mc2_comm_alg == "hierarchy" or request.lora or request.direct_reload:
        return False
    if mode == 1:
        return arch == "A3" and 1 < ep <= 32
    if not model.present:
        return False
    spec = model.value
    geometry = (
        spec.num_experts > 0 and spec.num_experts % ep == 0
        and 1 <= spec.top_k <= 16 and spec.moe_intermediate_size > 0
        and spec.hidden_size % 32 == spec.moe_intermediate_size % 32 == 0
    )
    if not geometry or not 1 < ep <= 64:
        return False
    if mode == 2:
        return arch in {"A3", "A5"}
    mx_mode = (arch == "A3" and "int8" in activation) or (arch == "A5" and bool(activation & _MX_DTYPES))
    return (
        mode == 3 and mx_mode and not request.sharded_shared_weights
        and not _catalog_fact(spec, "latent_moe")
    )


def _apply_constraints(
    states: dict[str, ResolvedFeatureState],
    explicit: Mapping[str, Override[bool]],
    model: Slot[ModelSpec],
    topology: ParallelTopology,
    request: FeatureRequestOptions,
    facts: _FeatureFacts,
    symbols: frozenset[str],
    arch: str,
    policy: StackBindingPolicy,
    eager: bool,
    mode: Literal[0, 1, 2, 3],
    requested_capture: Override[CaptureBoundaryPolicy],
    diagnostics: list[FeatureDiagnostic],
) -> CaptureBoundaryPolicy:
    tp, dp, ep, pp, pcp, dcp = topology.tp, topology.dp, topology.ep, topology.pp, topology.pcp, topology.dcp
    spec, serving = request.speculative, request.serving
    caps = facts.capabilities
    stack, phase, role = policy.stack_id, policy.phase, policy.role

    active = frozenset(feature for feature in states if _enabled(states, feature))

    def on(feature: str) -> bool:
        return feature in active

    def reject(feature: str, reason: str, source: FeatureSourceLayer = "mutual_exclusion") -> None:
        state = states[feature]
        diagnostics.append(FeatureDiagnostic(
            0 if source == "mutual_exclusion" else 1, reason.partition(":")[0],
            feature, state.upstream_ref or stack, reason,
        ))
        if state.state == "enabled":
            states[feature] = replace(
                state, state="rejected" if _explicitly_enabled(explicit, feature) else "disabled",
                reason=reason, source_layer=source,
            )

    is_moe, is_mla = caps["has_moe"], caps["has_mla"]
    is_sparse = caps["has_mla_indexer"]
    if on(_SP) and on(_QAR):
        reject(_QAR, "MX-02:sp_conflicts_with_quantized_allreduce")
    if on(_SP) and not (tp >= 2 and pp == 1 and arch in {"A2", "A3", "A5"}):
        reject(_SP, "MX-03:flashcomm1_topology_or_model")
    if on(_MC2) and on(_MSO):
        reject(_MSO, "MX-04:fused_mc2_conflicts_with_mso")
    if on(_MC2) and not _mc2_supported(mode, arch, ep, model, facts.routed_activation, request):
        reject(_MC2, "MX-05:fused_mc2_arch_mode_or_geometry")
    if on(_MLAPO):
        a5_dtypes = {"bf16", "bfloat16", "int8", "w8a8", "mxfp8", "mx_fp8", "fp8_e4m3", "fp8_e4m3fn"}
        allowed = (arch == "A5" and facts.attention_weights <= a5_dtypes) or (
            role == "pd_decode" and arch in {"A2", "A3"} and facts.attention_weights <= {"int8", "w8a8"}
        )
        unabsorbed = phase != "decode" and model.present and _catalog_fact(model.value, "unabsorbed_mla_prefill")
        if not (is_mla and allowed and facts.attention_weights and not caps["mla_qkv_a_gate_fused"]
                and not (is_sparse and dcp > 1) and not unabsorbed
                and not (model.present and model.value.is_standalone_draft)
                and symbols & {cann_symbols.MlaPrologV3WeightNz, cann_symbols.MlaPrologV4WeightNz}):
            reject(_MLAPO, "MX-06:mla_prolog_role_dtype_or_abi", "hardware_abi_gate")
    if requested_capture.specified:
        capture = requested_capture.value
    else:
        if stack == "diffusion-native" and not eager and _CAPTURE not in request.exclude_optimizations:
            capture = CaptureBoundaryPolicy(mode="full")
        else:
            capture = CaptureBoundaryPolicy(mode_by_phase=(("decode", "full"),) if on(_CAPTURE) else ())
    if eager and _capture_active(capture):
        reject(_CAPTURE, "MX-14:raw_eager_forbids_capture")
        capture = CaptureBoundaryPolicy()
    if topology.kvpp_group_size > 1:
        capture = replace(capture, mode="piecewise" if capture.mode in {"full", "mixed"} else capture.mode,
                          mode_by_phase=tuple((key, "piecewise" if val in {"full", "mixed"} else val)
                                              for key, val in capture.mode_by_phase))
    connector = serving.kv_transfer_connector
    if on("sparse_kv_offload") and not (
        arch in {"A2", "A3"} and role == "pd_decode" and pcp == dcp == pp == 1 and is_sparse
        and connector != "preempt_offload" and not caps["has_sfa_packed_fp8_kv"]
    ):
        reject("sparse_kv_offload", "MX-08:sparse_kv_offload_unavailable")
    offload = serving.offload_policy
    gqa_dcp_ok = model.present and any(
        plan.num_kv_heads > 0 and tp > plan.num_kv_heads and tp % plan.num_kv_heads == 0
        and dcp <= tp // plan.num_kv_heads
        for plan in model.value.layer_plans if plan.attention == "gqa"
    )
    if dcp > 1 and (
        dcp > tp or (caps["has_gqa"] and not gqa_dcp_ok)
        or not (caps["has_mla"] or caps["has_gqa"])
        or topology.kvpp_group_size > 1 or (model.present and model.value.engram.present)
        or on("dsv41_pcp_c2_ring_gather")
    ):
        reject("decode_context_parallel", "MX-09:dcp_model_or_topology")
    if pcp > 1 and caps["has_gdn"]:
        reject("prefill_context_parallel", "MX-09:pcp_unsupported_on_gdn")
    if on(_RECOVER) and not (
        spec.num_speculative_tokens > 0 and pp == dcp == 1
        and ((caps["has_gdn"] and pcp == 1)
             or (caps["has_kda"] and (not caps["has_dspark_draft"] or spec.method == "dspark")))
    ):
        reject(_RECOVER, "MX-10:recover_ssm_method_or_topology")
    if on("wy_cube_speculative_verify") and not _enabled(states, _RECOVER):
        reject("wy_cube_speculative_verify", "MX-10:wy_cube_requires_recover_ssm")
    if on("force_eplb"):
        supported = _qualified_eplb_mode(arch, bool(is_moe), on(_SP), tp, dp, ep, dcp)
        if supported != request.force_eplb_mode:
            reject("force_eplb", "MX-11:force_eplb_requires_aligned_mc2_caller")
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
    if request.enable_torch_compile == Override.of(False) or eager:
        for feature in _COMPILE_PASSES:
            if on(feature):
                reject(feature, "MX-14:compile_disabled")
    if request.breakable_cudagraph and on("enable_npugraph_ex"):
        states["enable_npugraph_ex"] = replace(states["enable_npugraph_ex"], state="disabled", reason="MX-14:breakable_cudagraph", source_layer="mutual_exclusion")
    if on("enable_kv_nz") and not (is_mla and not is_sparse and role == "pd_decode"):
        reject("enable_kv_nz", "MX-15:kv_nz_requires_pd_decode_mla")
    return capture


def _allreduce_dtype(request: FeatureRequestOptions, arch: str) -> QuantAllReduceDtype:
    default: QuantAllReduceDtype = "mxfp8" if arch == "A5" else "int8"
    return request.quantized_allreduce_dtype.value_or(default)


def _build_plan(
    policy: StackBindingPolicy,
    track: FeatureTrack,
    topology: ParallelTopology,
    arch: str,
    request: FeatureRequestOptions,
    facts: _FeatureFacts,
    states: Mapping[str, ResolvedFeatureState],
    bindings: tuple[ManifestBinding, ...],
    capture: CaptureBoundaryPolicy,
    eager: bool,
    mode: Literal[0, 1, 2, 3],
    diagnostics: tuple[FeatureDiagnostic, ...],
    composition_bound: Slot[tuple[int, int]],
) -> ResolvedFeatureMechanisms:
    spec, serving = request.speculative, request.serving
    caps = facts.capabilities
    qar_dtype, qar_min = _allreduce_dtype(request, arch), request.quantized_allreduce_min_numel
    tp = topology.tp

    def on(feature: str) -> bool:
        return _enabled(states, feature)

    rejected = tuple(item for item in diagnostics if states[item.operand].state == "rejected")
    if rejected and not request.allow_rejected_plan:
        raise ModelingError(", ".join(f"{item.operand}:{item.reason}" for item in rejected))
    buckets = request.capture_buckets
    if on(_SP):
        buckets = tuple(sorted({(bucket + tp - 1) // tp * tp for bucket in buckets}))
    fusion_options = {field: on(feature) for feature, field in _FUSION_FEATURES.items()}
    active_passes = tuple(sorted({
        binding.lowering_pass_id for binding in bindings
        if on(binding.mechanism_id) and _is_canonical_pass(binding.lowering_pass_id)
    }))
    diffusion = Slot(request.diffusion.entries)
    if not diffusion.present and policy.stack_id == "diffusion-native":
        diffusion = Slot.of(DiffusionFeatureConfig())
    if buckets and not capture.bucket_sets:
        capture = replace(capture, bucket_sets=(CaptureBucketSet("tokens", "tokens", buckets),))
    essence = request.essence.value_or(EngineFeatureEssenceIR())
    if capture != essence.capture or on(_SP) != essence.sequence_parallel.enabled:
        essence = replace(
            essence, capture=capture, sequence_parallel=replace(essence.sequence_parallel, enabled=on(_SP)),
        )
    return ResolvedFeatureMechanisms(
        policy.stack_id, track, policy.phase, policy.role, tuple(states.values()),
        GraphCaptureFeatureConfig(
            capture_mode=_CAPTURE_LABELS[_capture_mode(capture, policy.phase)],
            enable_torch_compile=on(_COMPILE),
            enable_npugraph_ex=on("enable_npugraph_ex"), breakable_cudagraph=request.breakable_cudagraph,
            capture_buckets=buckets, raw_eager_baseline=eager,
        ),
        ParallelShardingFeatureConfig(
            sp_enabled=on(_SP),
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
            low_rank_hc_aux_overlap=on("mhc_boundary_fusion_overlap") and bool(caps["has_low_rank_hc"]),
            gdn_prefill_chunk_size=32 if on("gdn_chunk32_prefill") else 64,
            recurrent_decode_native_kda=on("recurrent_decode_native_kernels") and bool(caps["has_kda"]),
            recurrent_decode_native_gdn=on("recurrent_decode_native_kernels") and bool(caps["has_gdn"]),
            enabled_passes=active_passes, **fusion_options,
        ),
        replace(spec, recover_ssm_enabled=on(_RECOVER), wy_cube_speculative_verify=on("wy_cube_speculative_verify"),
                mamba_cache_mode="align" if (on("enable_prefix_caching") or spec.mamba_cache_mode == "align") else spec.mamba_cache_mode),
        replace(serving, enable_prefix_caching=on("enable_prefix_caching"),
                sparse_kv_offload=on("sparse_kv_offload"), enable_kv_nz=on("enable_kv_nz"),
                async_scheduling=serving.async_scheduling or (on("eplb") and request.eplb_mode == "dynamic")),
        diffusion,
        resolved_abi_pins=tuple(AbiPinBinding(entry.selector, entry.implementation) for entry in policy.stack_bindings
                                if not eager and entry.selector not in request.exclude_optimizations
                                and entry.implementation.value not in request.exclude_optimizations),
        essence=essence, diagnostics=diagnostics, composition_bound=composition_bound,
    )


def _record_retired_request_rejections(
    request: FeatureRequestOptions, runtime_policy: StackRuntimePolicy, states: dict[str, ResolvedFeatureState],
) -> None:
    """Preserve rejection receipts for legacy callers at the resolver boundary."""
    if request.essence.specified:
        return
    rejected = []
    if request.dual_batch_overlap.value_or(False) and runtime_policy.reject_dual_batch_overlap:
        rejected.append(("dual_batch_overlap", "MX-01:dual_batch_overlap_unsupported"))
    if request.linear_sharding.placements:
        rejected.append(("local_projection_tp", "MX-07:local_projection_tp_topology_or_connector"))
    for feature, reason in rejected:
        states[feature] = ResolvedFeatureState(feature, "rejected", reason, "mutual_exclusion", "runtime_knob")


def _catalog_fact(model: ModelSpec, key: Literal["latent_moe", "unabsorbed_mla_prefill"]) -> bool:
    return any(name == key and bool(value) for name, value in model.catalog_facts)


def _manifest_mc2_mode(bindings: Mapping[str, ManifestBinding]) -> _MC2Mode:
    binding = bindings.get(_MC2)
    if binding is not None:
        for key, val in binding.options:
            if key == "enable_fused_mc2":
                if val in (0, 1, 2, 3):
                    if val == 0:
                        return 0
                    if val == 1:
                        return 1
                    if val == 3:
                        return 3
                else:
                    raise ModelingError(f"invalid_manifest_mc2_mode:{val}")
    return 2


class FeatureMechanismResolver(FeatureResolver):
    """Resolve caller, exclusion and stack policy before checking joint legality."""

    @staticmethod
    def select_manifest_bindings(
        bindings: tuple[ManifestBinding, ...],
        *,
        track: FeatureTrack,
        arch: str,
        phase: Slot[str],
        capabilities: Mapping[str, bool | int | str],
    ) -> tuple[ManifestBinding, ...]:
        """Select applicable bindings by canonical identity, retaining distinct v2 binding IDs."""
        if track not in STACK_TRACKS:
            raise ModelingError(f"stack_track_invalid:{track!r}:expected={sorted(STACK_TRACKS)}")
        if track == "eager":
            return ()
        allowed = {"merged"} if track == "shipping" else {"merged", "unmerged_pr"}
        matched: dict[str | tuple[str, str], ManifestBinding] = {}
        def binding_key(binding: ManifestBinding) -> tuple[str, bool, str]:
            return binding.mechanism_id, binding.state != "merged", canonical_sha256((
                binding.ref, binding.lowering_pass_id, binding.archs, binding.models, binding.options,
                binding.capability_predicates, binding.phase_scope,
            ))

        for binding in sorted(bindings, key=binding_key):
            if binding.state in allowed and binding.matches("", arch, phase=phase, capabilities=Slot.of(capabilities)):
                key: str | tuple[str, str] = (binding.mechanism_id, binding.state)
                for name, value in binding.options:
                    if name == "binding_id":
                        if not isinstance(value, str):
                            raise ModelingError(f"invalid_manifest_binding_id:{binding.mechanism_id}")
                        key = value
                        break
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
        model: Slot[ModelSpec] = EMPTY_SLOT,
        topology: ParallelTopology = _DEFAULT_TOPOLOGY,
        composition: Slot[FeatureCompositionWitness] = EMPTY_SLOT,
    ) -> ResolvedFeatureMechanisms:
        # INV-STRUCT-FEATURE-COMP
        bound = Slot.of(composition.value.verify()) if composition.present else EMPTY_SLOT
        stack = stack_policy.stack_id
        runtime_policy = stack_runtime_policy(stack)
        default_track: FeatureTrack = "eager" if stack == "raw-eager" else "target" if stack == "ideal-target" else "shipping"
        track = request.feature_track.value_or(default_track)
        eager = stack == "raw-eager" or track == "eager"
        arch = hw.soc_arch
        requested_capture = _capture_policy(request)
        if request.essence.specified:
            request, explicit = _bind_typed_request(request, topology, request.essence.value, requested_capture)
        else:
            explicit = _build_explicit_requests(request, topology, requested_capture)
        facts = _feature_facts(model, arch, topology, weight_quant, request, _explicitly_enabled(explicit, _SP))
        bindings: tuple[ManifestBinding, ...] = ()
        if runtime_policy.recommend_config.present and not eager:
            bindings = self.select_manifest_bindings(
                resolve_runtime_stack(stack).bindings,
                track=track, arch=arch, phase=Slot.of(stack_policy.phase), capabilities=facts.capabilities,
            )
        active_bindings = {binding.mechanism_id: binding for binding in reversed(bindings)}
        states = _initial_states(explicit, active_bindings, request.exclude_optimizations)
        if ("force_eplb" in request.optimizations and request.force_eplb_mode == "off"
                and runtime_policy.recommend_config.present):
            request = replace(request, force_eplb_mode=resolve_force_eplb_mode(
                arch=arch, has_moe=bool(facts.capabilities["has_moe"]), sp_enabled=_enabled(states, _SP),
                tp=topology.tp, dp=topology.dp, ep=topology.ep, dcp=topology.dcp,
            ))
            explicit["force_eplb"] = Override.of(True)
            states = _initial_states(explicit, active_bindings, request.exclude_optimizations)
        requested_mode = _prefer(request.enable_fused_mc2, request.env_enable_fused_mc2)
        mode = requested_mode.value if requested_mode.specified else _manifest_mc2_mode(active_bindings)
        symbols = frozenset(abi_snapshot.available_symbols) if abi_snapshot.soc_arch == arch else frozenset()
        diagnostics: list[FeatureDiagnostic] = []
        capture_mode = _apply_constraints(states, explicit, model, topology, request, facts, symbols, arch,
                                          stack_policy, eager, mode, requested_capture, diagnostics)
        _record_retired_request_rejections(request, runtime_policy, states)
        reported = {item.operand for item in diagnostics}
        diagnostics.extend(
            FeatureDiagnostic(0, state.reason.partition(":")[0], feature, stack, state.reason)
            for feature, state in states.items() if state.state == "rejected" and feature not in reported
        )
        return _build_plan(stack_policy, track, topology, arch, request, facts, states, bindings,
                           capture_mode, eager, mode, tuple(sorted(diagnostics)), bound)
