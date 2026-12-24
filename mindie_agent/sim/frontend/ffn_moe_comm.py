# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""FFN quantization plans, MoE EP transport, MC2/MegaMoE fusion and EPLB routing.

[Role] Bind activation and scale ports to the FFN quantization plan. Emit typed SSA
  for EPLB slot geometry, local routing, AllGather, AllToAll, AllToAllV, MC2 and MegaMoE.
[Invariants] L5 chooses transport from the resolved mechanism policy and routing plan.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends only to caller-provided builder and node list.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal, Protocol, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE_BF16
from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.quant import (
    apply_layer_quant_override,
)
from mindie_agent.sim.hub.lowering.ssa_ops import validate_routed_expert_partition
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract, uniform_incoming_rows
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec, MoeRoutingKernelSpec
from mindie_agent.sim.ir.logical_graph import EventId, LogicalOpNode, StreamId, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    FusedExpertTransportGeometry,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    ExpertAssignmentLedger,
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import (
    MoeTransportKind,
    TensorLayout,
    parse_scale_format,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    OpAlgebraicSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.moe_transport import (
    Mc2StagedSpecBundle,
    MoeEpLoadEstimate,
    MoeEpTokenPartition,
    bind_ep_collective_node_contracts,
    bind_mc2_staged_node_contracts,
    build_mc2_staged_bundle,
    megamoe_quant_contract,
    resolve_ep_load_estimate,
    resolve_ep_owner,
    resolve_ep_token_partition,
)
from mindie_agent.sim.prediction.collectives.moe_transport import (
    build_ep_routing_realization as _build_ep_routing_impl,
)
from mindie_agent.sim.prediction.sharding.routing import (
    expert_assignment_ledger,
)
from mindie_agent.sim.prediction.sharding.routing import (
    ledger as _force_eplb_ledger,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    QuantPair,
    SsaCollectivePadPolicy,
    SsaMoeRoutingKind,
    SsaMoeTransportKind,
    SsaNodeContractSpec,
    SsaOpSpec,
    SsaShardingFactor,
)
from mindie_agent.sim.resolve.stack_solvers import (
    SolvedParallelTopology,
    compute_mc2_tokens_capacity,
    select_capture_bucket,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import FfnActivation, LayerAttention, LayerFfn, LayerPlan
from mindie_agent.sim.schema.parallel import ParallelSpec as SchemaParallelSpec
from mindie_agent.sim.schema.tensors import TensorLayout as SchemaTensorLayout
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.overrides import UNSET, is_set
from mindie_agent.sim.spec.types import MoeRoutingAssumptionKind

from .common import LayerBuildContext, ReplicaBuildContext, make_op_family
from .ffn_quant import (
    ContractLinearMethod,
    FfnQuantCategory,
    FfnQuantizedEpilogue,
    LinearQuantPlan,
    ScaleFormat,
    build_matrix_quant_contract,
    expert_group_encoding,
    ffn_quant_params,
    ffn_quantized_epilogue,
    plan_from_token,
    resolve_ffn_quant_plan,
    resolve_linear_quant_plan,
    scale_slot,
)
from .modes import (
    AttentionProvider,
    CaptureMode,
    CollapseMode,
    CommKind,
    ExecutionRole,
    ExecutionTrack,
    ForceEplb,
    RoutingPolicy,
    StackKind,
    StepKind,
)
from .quantization import (
    ActivationQuant,
    QuantPreset,
)
from .spmd import SpmdPlan, plan_spmd_sharding

MoeTransportMode = Literal[
    "local", "allgather", "alltoall", "alltoallv", "ep_alltoall", "mc2_staged", "megamoe",
]
_MEGAMOE_MAX_EP = 64
_MEGAMOE_TOP_K_LIMIT = 16
_MEGAMOE_WIDTH_ALIGN = 32
_MEGAMOE_BASE_WEIGHTS = frozenset({DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT4})
_MEGAMOE_MX_ALL_WEIGHTS = frozenset({DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT4, QuantPreset.MXFP8, QuantPreset.MXFP4, DTypeCode.FP4_E2M1})
_MEGAMOE_MX_FORMATS = frozenset({QuantPreset.MXFP8, QuantPreset.MXFP4, DTypeCode.FP8_E4M3, DTypeCode.FP4_E2M1})
_MEGAMOE_ALLOWED_ACTS = frozenset({FfnActivation.SILU, FfnActivation.SWIGLU, FfnActivation.SITU})
_INT32_BYTES = 4
_MC2_V3_STATUS_REC_BYTES = 8
_DEFAULT_PORT_OUTPUT = PortName("output")
_DEFAULT_ELEMENTWISE_FAMILY = OpFamilyId("elementwise")
_ConfigureOp: TypeAlias = Callable[[SsaOpSpec], SsaOpSpec]
_DISPATCH_FFN_BF16_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="405617bae227fe5b097ff163efaa60bb7f22c698",
    relative_path="csrc/mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h",
    source_sha256="b22b033d36406958bdf87de1489d207377836b0dfbfbc17148743952ddd35094",
).to_declaration("DispatchFFNCombineBF16")


def resolve_router_dtypes(plan: LayerPlan, model: ModelSpec, act_dtype: DTypeCode) -> tuple[DTypeCode | None, DTypeCode]:
    """Return ``(router_input_cast_dtype_or_None, router_output_dtype)`` from structural traits."""
    fp32_gate = False
    for fact_key, fact_val in reversed(model.catalog_facts):
        if fact_key == "need_fp32_gate":
            if fact_val is False:
                out_dt = parse_dtype_code(plan.router_output_dtype) if plan.router_output_dtype else act_dtype
                return None, out_dt
            fp32_gate = fact_val is True
            break
    if fp32_gate or (plan.attention == LayerAttention.GQA and plan.router_noaux_tc):
        return DTypeCode.FP32, DTypeCode.FP32
    eff_in = plan.router_dtype.strip().lower()
    in_dt = parse_dtype_code(eff_in) if eff_in in {DTypeCode.BF16, DTypeCode.FP16} else None
    if in_dt == act_dtype:
        in_dt = None
    out_dt = parse_dtype_code(plan.router_output_dtype) if plan.router_output_dtype else DTypeCode.FP32
    return in_dt, out_dt


def is_raw_eager_runtime(rctx: ReplicaBuildContext) -> bool:
    """True when the scenario or runtime stack executes in raw-eager or eager feature track."""
    rt = rctx.runtime
    sc = rt.stack_context
    policy = rt.execution_overrides.execution_policy
    return (
        rctx.scenario.spec.env.stack in {StackKind.RAW_EAGER, StackKind.RAW_EAGER_DASH}
        or sc.raw_eager
        or sc.stack_id in {StackKind.UNSET, StackKind.RAW_EAGER, StackKind.RAW_EAGER_DASH}
        or sc.feature_track == ExecutionTrack.EAGER
        or sc.stack_track.strip().lower() == ExecutionTrack.RAW_EAGER
        or (policy.present and policy.value.raw_eager.value_or(False))
    )


def _effective_torch_compile(rctx: ReplicaBuildContext) -> bool:
    """Resolve effective ``torch.compile`` state honoring model ``supports_torch_compile`` facts."""
    rt = rctx.runtime
    if is_raw_eager_runtime(rctx) or not rt.enable_torch_compile:
        return False
    if is_set(rctx.scenario.spec.opt.torch_compile):
        return bool(rctx.scenario.spec.opt.torch_compile)
    raw_track = rctx.scenario.spec.opt.feature_track
    track = (
        raw_track.strip().lower()
        if is_set(raw_track)
        else rt.stack_context.stack_track.strip().lower()
    )
    if track in {ExecutionTrack.PROPOSED, ExecutionTrack.TARGET}:
        return True
    for key, val in rctx.model.catalog_facts:
        if key == "supports_torch_compile":
            return bool(val)
    return True


def uses_moe_muls_add(rctx: ReplicaBuildContext, plan: LayerPlan) -> bool:
    """True when compiled shared+routed residual join lowers to fused ``muls_add_kernel``."""
    rt = rctx.runtime
    return (
        _effective_torch_compile(rctx)
        and not plan.shared_expert_gate
        and not plan.hyper_connections
        and plan.hc_lowrank <= 0
        and plan.hc_final_collapse == CollapseMode.LEARNED
        and float(plan.routed_scaling_factor) != 1.0
        and rt.execution_overrides.fuse_muls_add.value_or(True)
    )


@dataclass(frozen=True, slots=True)
class EplbSlotGeometry:
    """Resolved per-rank physical expert slot geometry including EPLB redundancy."""

    logical_experts: int
    physical_experts: int
    local_base_experts: int
    local_redundant_experts: int
    local_physical_experts: int
    total_redundant_slots: int
    local_expert_ids: tuple[int, ...]
    expert_range_start: int
    expert_range_end: int
    force_eplb_active: bool


@dataclass(frozen=True, slots=True)
class MoeTransportDecision:
    """Policy-driven MoE transport mode bound strictly to ``ResolvedStep``."""

    mode: MoeTransportMode
    effective_fused_mc2: int
    fuse_shared_expert: bool
    mc2_dispatch_native: str
    mc2_combine_native: str
    comm_mode_tag: str
    prefill_mc2_active: bool
    use_v2_local_routing: bool


@dataclass(frozen=True, slots=True)
class MoeDispatchArtifacts:
    """SSA tensors and patch metadata emitted by MoE dispatch/transport stage."""

    decision: MoeTransportDecision
    eplb: EplbSlotGeometry
    expert_in: TensorValue
    group_rows: tuple[int, ...]
    ep_routing: Slot[RoutingRealizationContract]
    local_inverse_idx: TensorValue | None
    gathered_weights: TensorValue | None
    local_pack_spec: MoeRoutingKernelSpec | None
    dispatch_op_id: str
    allgather_op_ids: tuple[str, ...]
    fused_output: TensorValue | None
    megamoe_geometry: Slot[FusedExpertTransportGeometry]
    megamoe_level: int
    partition: MoeEpTokenPartition
    expected_active_experts: Slot[float] = EMPTY_SLOT
    mc2_bundle: Mc2StagedSpecBundle | None = None
    mc2_meta_ports: tuple[tuple[PortName, TensorValue], ...] = ()
    dispatch_quantized: bool = False
    dispatch_scale_dtype: Slot[DTypeCode] = EMPTY_SLOT
    dispatch_scale_shape: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = ()
    dispatch_scale_bytes: int = 0
    dispatch_scale_group: int = 0
    dispatch_scale: TensorValue | None = None
    reorder_op_id: str = ""
    reorder_inv_map: TensorValue | None = None
    allgather_axis: Literal["ep", "dp"] = "ep"
    allgather_group: int = 1
    allgather_sp_active: bool = False
    allgather_quant_plan: LinearQuantPlan | None = None
    assignment_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT
    force_eplb_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT
    expert_tokens_op_id: str = ""


def balanced_expert_rows(routed_tokens: int, local_slots: int) -> tuple[int, ...]:
    """Partition ``routed_tokens`` evenly across ``local_slots`` local expert slots."""
    slots = max(1, local_slots)
    base, rem = divmod(max(0, routed_tokens), slots)
    return tuple(base + (1 if idx < rem else 0) for idx in range(slots))


def _schema_parallel(p: SolvedParallelTopology) -> SchemaParallelSpec:
    ep = max(1, p.ep)
    return SchemaParallelSpec(
        tp=p.tp, dp=p.dp, ep=ep, pp=p.pp, pcp=p.pcp, dcp=p.dcp,
        expert_tp=Slot.of(p.etp) if ep > 1 else EMPTY_SLOT,
        redundant_experts_per_rank=p.redundant_experts_per_rank,
    )


def resolve_eplb_slot_geometry(
    plan: LayerPlan, parallel: SolvedParallelTopology, replica: int, *, force_eplb_mode: str,
) -> EplbSlotGeometry:
    """Resolve physical local expert slots via canonical ``expert_slot_plan``."""
    num_experts, ep = plan.num_experts, max(1, parallel.ep)
    slot_plan = expert_slot_plan(plan, _schema_parallel(parallel))
    ep_rank = resolve_ep_owner(ep=ep, dp=parallel.dp, replica=replica)
    l_base, l_red = slot_plan.base_slots_by_rank[ep_rank], slot_plan.redundant_slots_by_rank[ep_rank]
    t_base, t_red = sum(slot_plan.base_slots_by_rank), sum(slot_plan.redundant_slots_by_rank)
    base_ids, _ = slot_plan.split_expert_ids(ep_rank)
    return EplbSlotGeometry(
        num_experts, t_base + t_red, l_base, l_red, l_base + l_red, t_red,
        slot_plan.expert_ids_by_rank[ep_rank], min(base_ids) if base_ids else 0,
        (max(base_ids) + 1) if base_ids else num_experts, force_eplb_mode != ForceEplb.OFF,
    )


def build_ep_routing_realization(
    *, stage: int, layer_idx: int, role: str, ep: int, eplb: EplbSlotGeometry,
    top_k: int, tokens: int, group_rows: tuple[int, ...], verify_width: int,
    padded_transport_tokens: int | None = None, is_probabilistic: bool = False,
) -> RoutingRealizationContract:
    """Build exact conserved ``RoutingRealizationContract`` for balanced or EPLB EP."""
    return _build_ep_routing_impl(
        stage=stage, layer_idx=layer_idx, role=role, ep=ep, logical_experts=eplb.logical_experts,
        physical_experts=eplb.physical_experts, total_redundant_slots=eplb.total_redundant_slots,
        force_eplb_active=eplb.force_eplb_active, top_k=top_k, tokens=tokens, group_rows=group_rows,
        verify_width=verify_width, padded_transport_tokens=padded_transport_tokens, is_probabilistic=is_probabilistic,
    )


def _megamoe_geometry_supported(model: ModelSpec, ep: int) -> bool:
    return (
        1 < ep <= _MEGAMOE_MAX_EP
        and model.num_experts > 0 and model.num_experts % ep == 0
        and 1 <= model.top_k <= _MEGAMOE_TOP_K_LIMIT
        and model.moe_intermediate_size > 0
        and model.hidden_size % _MEGAMOE_WIDTH_ALIGN == 0
        and model.moe_intermediate_size % _MEGAMOE_WIDTH_ALIGN == 0
    )


def _installed_providers(ctx: LayerBuildContext) -> frozenset[str]:
    env_slot = ctx.replica_ctx.runtime.environment
    return frozenset(env_slot.value.installed_providers) if env_slot.present else frozenset()


def _normalized_request_views(
    rctx: ReplicaBuildContext, dp_tokens: int,
) -> Mapping[int, tuple[RequestView, ...]]:
    raw_views = rctx.request_views
    if (
        raw_views
        and rctx.role != ExecutionRole.DRAFT.value
        and any(v.draft_proposal_tokens > 0 for views in raw_views.values() for v in views)
        and (rctx.replica not in raw_views or sum(v.q_len for v in raw_views[rctx.replica]) < dp_tokens)
    ):
        return {
            rep: tuple(replace(v, q_len=v.verify_query_len) if v.draft_proposal_tokens > 0 else v for v in views)
            for rep, views in raw_views.items()
        }
    return raw_views


def _resolve_dp_valid_tokens(rctx: ReplicaBuildContext) -> tuple[int, ...]:
    par = rctx.scenario.parallel
    dp_tokens = (
        sum(rctx.q_lens)
        if (par.tp > 1 and rctx.q_lens and sum(rctx.q_lens) > rctx.active_tokens)
        else rctx.active_tokens
    )
    raw_views = _normalized_request_views(rctx, dp_tokens)
    if par.dp > 1 and raw_views:
        valid = tuple(
            sum(v.q_len for rep_k, views in raw_views.items() if rep_k == rep for v in views if not v.padding)
            for rep in range(par.dp)
        )
        if any(v > 0 for v in valid):
            return valid
        return tuple(
            sum(v.q_len for rep_k, views in raw_views.items() if rep_k == rep for v in views)
            for rep in range(par.dp)
        )
    return (dp_tokens,)


class _TransportDecisionFactory(Protocol):
    def __call__(
        self,
        mode: MoeTransportMode,
        *,
        fused: int = 0,
        fuse_shared: bool = False,
        tag: str = "",
        prefill_mc2: bool = False,
    ) -> MoeTransportDecision: ...


def _resolve_megamoe_decision(
    ctx: LayerBuildContext,
    eplb: EplbSlotGeometry,
    *,
    routed_weight_tag: str,
    routed_is_mx: bool,
    has_shared: bool,
    shared_qplan: LinearQuantPlan | None,
    has_latent: bool,
    shared_inter_matches: bool,
    phase_mc2: int,
    prefill_mc2_active: bool,
    make_decision: _TransportDecisionFactory,
) -> MoeTransportDecision | None:
    rctx, plan = ctx.replica_ctx, ctx.plan
    par, mc = rctx.scenario.parallel, rctx.scenario.moe_comm
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    ep = par.ep
    if mc.requested_fused_mc2 <= 0:
        return None
    providers = _installed_providers(ctx)
    act_kind = plan.activation_kind
    supports_mx = moe_policy.supports_mxfp_quant
    allowed_w = _MEGAMOE_MX_ALL_WEIGHTS if supports_mx else _MEGAMOE_BASE_WEIGHTS
    ckpt_ok = True
    if not supports_mx and rctx.model.quant.present:
        ckpt_w = apply_layer_quant_override(rctx.model.quant.value, plan).format_for("routed_expert").strip().lower()
        ckpt_ok = ckpt_w not in _MEGAMOE_MX_FORMATS
    std_clamped = (
        act_kind in {FfnActivation.SWIGLU, FfnActivation.SILU, FfnActivation.SWIGLU_CLAMPED}
        and plan.swiglu_alpha == 1.0
        and plan.swiglu_beta == 0.0
    )
    is_bf16_lvl1 = moe_policy.supports_megamoe_level1_bf16 and routed_weight_tag == DTypeCode.BF16
    act_ok = (
        (act_kind in {FfnActivation.SWIGLU, FfnActivation.SILU} and plan.swiglu_limit <= 0.0)
        if is_bf16_lvl1
        else (
            (act_kind in _MEGAMOE_ALLOWED_ACTS and plan.swiglu_limit <= 0.0)
            or std_clamped
            or (supports_mx and routed_is_mx and act_kind == FfnActivation.SWIGLUOAI)
        )
    )
    fused_base_ok = (
        moe_policy.supports_megamoe and par.etp == 1
        and (not eplb.force_eplb_active or rctx.active_tokens * par.dp >= ep)
        and _megamoe_geometry_supported(rctx.model, ep)
        and routed_weight_tag in allowed_w and ckpt_ok and act_ok
    )
    sh = rctx.runtime.sharding_overrides
    raw_opt_comm = rctx.scenario.spec.opt.moe_comm_mode
    dynamic_mc2_mode = (
        sh.moe_comm_mode.strip().lower() == CommKind.DYNAMIC.value
        or (is_set(raw_opt_comm) and raw_opt_comm == CommKind.AUTO.value)
    )
    if (
        moe_policy.supports_megamoe_level1_bf16 and phase_mc2 == 1 and fused_base_ok
        and rctx.scenario.capture.torch_compile and ep <= 32
        and (is_bf16_lvl1 or dynamic_mc2_mode or AttentionProvider.CANN_OPS_TRANSFORMER not in providers)
    ):
        return make_decision("megamoe", fused=1, fuse_shared=False, prefill_mc2=prefill_mc2_active)
    if phase_mc2 >= 2 and fused_base_ok and AttentionProvider.CANN_OPS_TRANSFORMER in providers:
        if is_bf16_lvl1:
            return make_decision("megamoe", fused=1, fuse_shared=False, prefill_mc2=prefill_mc2_active)
        level3_q_ok = (supports_mx and routed_is_mx) or (moe_policy.supports_megamoe_int8_l3 and routed_weight_tag == DTypeCode.INT8)
        shared_q_ok = (
            True if shared_qplan is None
            else (
                (supports_mx and shared_qplan.is_mx and (
                    shared_qplan.tag == routed_weight_tag
                    or (
                        routed_weight_tag == QuantPreset.MXFP4 and shared_qplan.tag == QuantPreset.MXFP8
                        and plan.uses_latent_mqa and plan.hyper_connections
                        and shared_qplan.quant_act_dtype == DTypeCode.FP8_E4M3
                    )
                ))
                or (moe_policy.supports_megamoe_int8_l3 and shared_qplan.weight_dtype == DTypeCode.INT8 and shared_qplan.act_quant_kind != ActivationQuant.NONE.value)
            )
        )
        can_fuse_shared = (
            phase_mc2 == 3 and mc.megamoe_shared_expert_fusion and level3_q_ok and shared_q_ok
            and has_shared and not has_latent and shared_inter_matches
            and not plan.shared_expert_gate and (par.shared_expert_dp or par.tp == 1)
        )
        return make_decision("megamoe", fused=3 if can_fuse_shared else 2, fuse_shared=can_fuse_shared, prefill_mc2=prefill_mc2_active)
    return None


def resolve_moe_transport_decision(
    ctx: LayerBuildContext, eplb: EplbSlotGeometry, *,
    routed_weight_tag: str, routed_is_mx: bool, has_shared: bool,
    shared_qplan: LinearQuantPlan | None = None, has_latent: bool = False,
    shared_inter_matches: bool = True,
) -> MoeTransportDecision:
    """Resolve effective MoE transport mode strictly from resolved policy & phase."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    par, mc = rctx.scenario.parallel, rctx.scenario.moe_comm
    policy_bundle = rctx.scenario.stack_policy_bundle
    moe_policy = policy_bundle.moe
    ep = par.ep
    mc2_disp = "MoeDistributeDispatchV3" if moe_policy.mc2_staged_uses_v3 else "MoeDistributeDispatchV2"
    mc2_comb = "MoeDistributeCombineV3" if moe_policy.mc2_staged_uses_v3 else "MoeDistributeCombineV2"
    use_v2 = moe_policy.mc2_local_routing_v2

    def _make(
        mode: MoeTransportMode, *, fused: int = 0, fuse_shared: bool = False,
        tag: str | None = None, prefill_mc2: bool = False,
    ) -> MoeTransportDecision:
        return MoeTransportDecision(
            mode=mode, effective_fused_mc2=fused, fuse_shared_expert=fuse_shared,
            mc2_dispatch_native=mc2_disp, mc2_combine_native=mc2_comb,
            comm_mode_tag=mode if tag is None else tag,
            prefill_mc2_active=prefill_mc2, use_v2_local_routing=use_v2,
        )

    if ep <= 1:
        return _make("local")
    rt = rctx.runtime
    sh = rt.sharding_overrides
    is_prefill = rctx.step.phase == StepKind.PREFILL.value
    prefill_mc2_active = is_prefill and mc.prefill_mc2
    phase_mc2 = mc.effective_fused_mc2 if ((not is_prefill) or mc.prefill_mc2) else 0
    raw_opt_comm = rctx.scenario.spec.opt.moe_comm_mode
    explicit_comm = raw_opt_comm if is_set(raw_opt_comm) else "auto"
    is_raw_eager = is_raw_eager_runtime(rctx) or not moe_policy.supports_optional_fusions
    force_eplb_ag = eplb.force_eplb_active and sh.force_eplb_transport == CommKind.ALLGATHER.value
    runtime_ag = rt.moe_recipe == CommKind.ALLGATHER.value or sh.moe_comm_mode == CommKind.ALLGATHER.value or force_eplb_ag
    dyn_disabled = sh.moe_dynamic_comm_enabled.present and not sh.moe_dynamic_comm_enabled.value
    if mc.moe_comm_mode == CommKind.ALLGATHER.value or explicit_comm == CommKind.ALLGATHER.value or runtime_ag:
        return _make("allgather")
    if mc.moe_comm_mode == CommKind.ALLTOALLV.value or explicit_comm == CommKind.ALLTOALLV.value:
        return _make("alltoallv")
    if mc.moe_comm_mode == CommKind.EP_ALLTOALL.value or explicit_comm == CommKind.EP_ALLTOALL.value:
        return _make("ep_alltoall")
    if explicit_comm == CommKind.ALLTOALL.value or (is_raw_eager and not eplb.force_eplb_active):
        return _make("alltoall")
    mega_dec = _resolve_megamoe_decision(
        ctx, eplb, routed_weight_tag=routed_weight_tag, routed_is_mx=routed_is_mx,
        has_shared=has_shared, shared_qplan=shared_qplan, has_latent=has_latent,
        shared_inter_matches=shared_inter_matches, phase_mc2=phase_mc2,
        prefill_mc2_active=prefill_mc2_active, make_decision=_make,
    )
    if mega_dec is not None:
        return mega_dec
    allow_mc2_default = (not is_prefill) or mc.prefill_mc2 or eplb.force_eplb_active
    if explicit_comm == CommKind.MC2.value or (allow_mc2_default and (mc.moe_comm_mode == CommKind.MC2.value or phase_mc2 > 0)):
        return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
    if dyn_disabled:
        return _make("alltoall")
    top_k = plan.top_k or rctx.model.top_k or 1
    mc2_cap = compute_mc2_tokens_capacity(
        tensor_parallel_size=par.tp,
        max_num_seqs=rctx.scenario.capacity.max_num_seqs,
        max_num_batched_tokens=rctx.scenario.capacity.max_num_batched_tokens,
        verify_width=rctx.step.verify_width,
        decode_capture_buckets=rctx.scenario.capture.decode_capture_buckets,
        graph_capture_mode=rctx.scenario.capture.capture_mode,
        prefill_mc2=mc.prefill_mc2,
        effective_fused_mc2=mc.effective_fused_mc2,
        megamoe_supported=mc.megamoe_supported,
    )
    sel = moe_policy.select_moe_comm_mode(
        moe_policy,
        moe_policy.build_comm_selector_inputs(
            world_size_across_dp=par.world_size, pipeline_parallel_size=par.pp, tensor_parallel_size=par.tp,
            ep_world_size=ep, num_experts_per_tok=top_k, local_physical_experts=eplb.local_physical_experts,
            dp_valid_tokens=_resolve_dp_valid_tokens(rctx), mc2_tokens_capacity=mc2_cap,
            enable_expert_parallel=ep > 1, dp_size=par.dp, is_moe=True,
        ),
    )
    if sel.comm_type == CommKind.MC2.value:
        return _make("mc2_staged", fused=phase_mc2, tag="mc2", prefill_mc2=prefill_mc2_active)
    if sel.comm_type == CommKind.ALLGATHER.value:
        return _make("allgather")
    if sel.comm_type == CommKind.LOCAL.value:
        return _make("local")
    return _make("alltoall")


def with_capacity_outputs(node: SsaOpSpec, cap: int, *, expand_ports: frozenset[str]) -> SsaOpSpec:
    """Attach MC2 storage capacity layout onto ``node.ports`` without altering active logical rows."""
    if not node.logical_outputs or len(node.logical_outputs[0].shape) < 1 or cap <= node.logical_outputs[0].shape[0]:
        return node
    prim = node.logical_outputs[0]
    prim_cap = (cap, *prim.shape[1:])
    out_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(prim.shape), storage_shape=Slot.of(prim_cap)))
    t_outs = tuple(
        TensorGeometry(
            PortName(sp.name), Slot.of(sp.dtype), Slot.of(sp.shape),
            layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(sp.shape),
                storage_shape=Slot.of((cap, *sp.shape[1:]) if sp.name in expand_ports else sp.shape),
            )),
        )
        for sp in node.logical_outputs
    )
    return replace(node, ports=replace(node.ports, output_layout=out_lay, tensor_outputs=t_outs))


class SinglePassFfnEmitter:
    """Append-only single-pass SSA builder emitting finalized ``LogicalOpNode``s."""

    __slots__ = ("ctx", "nodes", "rctx", "_counter", "_used_op_ids", "_view_temporaries", "_read_barriers")

    def __init__(self, ctx: LayerBuildContext) -> None:
        self.ctx = ctx
        self.rctx = ctx.replica_ctx
        self.nodes: list[LogicalOpNode] = []
        self._used_op_ids: set[str] = set()
        self._view_temporaries: dict[TensorValue, str] = {}
        self._counter = 0
        self._read_barriers: tuple[tuple[TensorValue, NodeId], ...] = ()

    def order_reads_after(self, source: TensorValue, predecessor: TensorValue) -> None:
        """Declare a stream dependency for subsequent consumers of a specific SSA port."""
        if source.producer not in self._used_op_ids or predecessor.producer not in self._used_op_ids:
            raise ModelingError("shared_expert_barrier_requires_emitted_values")
        self._read_barriers += ((source, NodeId(predecessor.producer)),)

    def new_builder(self) -> LogicalGraphBuilder:
        return LogicalGraphBuilder(
            prefix=self.ctx.prefix, layer_idx=self.ctx.layer_idx, role=self.rctx.role,
            stage=self.ctx.stage, requests=self.rctx.request_ids, replica=self.rctx.replica,
            capture_intent=Slot.of(self.rctx.capture_intent), read_barriers=self._read_barriers,
        )

    def _op_name(self, name: str, default_stem: str) -> str:
        if name:
            return name
        idx = self._counter
        self._counter += 1
        return f"{default_stem}_{idx}"

    def append_finalized(self, node: LogicalOpNode) -> LogicalOpNode:
        if node.op_id in self._used_op_ids:
            raise ModelingError(f"duplicate_ssa_op_id:{node.op_id}")
        self._used_op_ids.add(node.op_id)
        self.nodes.append(node)
        return node

    def _view_temp(self, x: TensorValue) -> str:
        if x in self._view_temporaries:
            return self._view_temporaries[x]
        return ""

    def _merge_shared_temps(
        self,
        inputs: tuple[tuple[PortName, TensorValue], ...],
        explicit: Mapping[PortName, str] | None = None,
    ) -> dict[PortName, str] | None:
        merged: dict[PortName, str] = {}
        for port, val in inputs:
            if tmp := self._view_temp(val):
                merged[port] = tmp
        if explicit is not None:
            merged.update(explicit)
        return merged or None

    def _emit_values(
        self,
        b: LogicalGraphBuilder,
        raw_outputs: tuple[TensorValue, ...],
        *,
        configure: _ConfigureOp | None = None,
    ) -> tuple[TensorValue, ...]:
        # View materializations belong to their own primitives. Only the
        # producer of these returned values receives the requested contract.
        def select(spec: SsaOpSpec) -> SsaOpSpec:
            if configure is not None and spec.op_id == raw_outputs[0].producer:
                return configure(spec)
            return spec

        for node in b.emit_logical_nodes(configure=select if configure is not None else None):
            self.append_finalized(node)
        return raw_outputs

    def input(
        self, name: str, shape: tuple[int, ...], dtype: DTypeCode,
        *, producer: NodeId | None = None, port: PortName = _DEFAULT_PORT_OUTPUT,
    ) -> TensorValue:
        return self.new_builder().input(name, shape, dtype, producer=producer, port=port)

    def narrow(self, x: TensorValue, *, axis: int, start: int, length: int, shared_temporary: str = "") -> TensorValue:
        tv = self.new_builder().narrow(x, axis=axis, start=start, length=length, shared_temporary=shared_temporary)
        if shared_temporary:
            self._view_temporaries[tv] = shared_temporary
        return tv

    def materialize_view(
        self, x: TensorValue, *, name: str = "", recipe: str = "",
        required_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        shared_temporary: str = "", configure: _ConfigureOp | None = None,
    ) -> TensorValue:
        b = self.new_builder()
        tv = b.materialize_view(
            x, name=self._op_name(name, "materialize"), recipe=recipe,
            required_dtype=required_dtype,
            shared_temporary=shared_temporary or self._view_temp(x),
        )
        return self._emit_values(b, (tv,), configure=configure)[0]

    def norm(
        self, x: TensorValue, *, kind: Literal["rmsnorm", "layernorm", "add_rmsnorm"] = "rmsnorm",
        eps: Slot[float] = EMPTY_SLOT, gamma_offset: float = 0.0, has_weight: bool = True,
        name: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None, primary_output: PortName = _DEFAULT_PORT_OUTPUT,
    ) -> TensorValue:
        b = self.new_builder()
        res = b.norm(
            x, kind=kind, eps=eps, gamma_offset=gamma_offset, has_weight=has_weight,
            name=self._op_name(name, kind), shared_temporary=self._view_temp(x), primary_output=primary_output,
        )
        if capture.present:
            b.configure_node(res.normed, SsaNodeContractSpec(capture=capture))
        outs = self._emit_values(b, (res.normed,), configure=configure)
        return outs[0]

    def matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int], transpose_b: bool = True,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, control_deps: tuple[NodeId, ...] = (),
        name: str = "", stream: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None, router: bool = False,
    ) -> TensorValue:
        b = self.new_builder()
        out = b.matmul(
            x, weight_shape=weight_shape, transpose_b=transpose_b, output_dtype=output_dtype,
            weight_dtype=weight_dtype, compute_dtype=compute_dtype, control_deps=control_deps,
            name=self._op_name(name, "matmul"), shared_temporary=self._view_temp(x),
            stream=stream, capture=capture, router=router,
        )
        return self._emit_values(b, (out,), configure=configure)[0]

    def grouped_matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int, int], group_rows: tuple[int, ...] = (),
        transpose_b: bool = False, weight_layout: TensorLayout = "NZ",
        group_list_encoding: Literal["none", "cumsum", "count", "key_value"] = "count",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, name: str = "",
        capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None,
    ) -> TensorValue:
        b = self.new_builder()
        out = b.grouped_matmul(
            x, weight_shape=weight_shape, group_rows=group_rows, transpose_b=transpose_b,
            weight_layout=weight_layout, group_list_encoding=group_list_encoding,
            output_dtype=output_dtype, weight_dtype=weight_dtype, compute_dtype=compute_dtype,
            name=self._op_name(name, "grouped_matmul"), shared_temporary=self._view_temp(x),
            capture=capture,
        )
        return self._emit_values(b, (out,), configure=configure)[0]

    def collective(
        self, x: TensorValue, *, kind: Literal["allgather", "reduce_scatter", "allreduce", "alltoall", "alltoallv"],
        axis: MeshAxisName = "ep", group_size: int = 1, dim: int = 0,
        ordered_group_ranks: tuple[int, ...] = (),
        pad_policy: SsaCollectivePadPolicy = "forbid",
        control_deps: tuple[NodeId, ...] = (),
        name: str = "", stream: str = "",
        capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None,
    ) -> TensorValue:
        b = self.new_builder()
        out = b.collective(
            x, kind=kind, axis=axis, group_size=group_size, dim=dim,
            ordered_group_ranks=ordered_group_ranks, pad_policy=pad_policy,
            control_deps=control_deps, name=self._op_name(name, kind),
            stream=stream, capture=capture,
        )
        return self._emit_values(b, (out,), configure=configure)[0]

    def dynamic_quant(
        self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.INT8, scale_dtype: DTypeCode = DTypeCode.FP32,
        group: int = 0, pack: int = 1, name: str = "",
        configure: _ConfigureOp | None = None,
    ) -> QuantPair:
        b = self.new_builder()
        pair = b.dynamic_quant(x, dtype=dtype, scale_dtype=scale_dtype, group=group, pack=pack, name=self._op_name(name, "dynamic_quant"))
        p, s = self._emit_values(b, (pair.payload, pair.scale), configure=configure)
        return QuantPair(payload=p, scale=s)

    def dynamic_mx_quant(
        self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.FP8_E4M3, scale_dtype: DTypeCode = DTypeCode.FP8_E8M0,
        group: int = 32, pack: int = 2, name: str = "",
        configure: _ConfigureOp | None = None,
    ) -> QuantPair:
        b = self.new_builder()
        pair = b.dynamic_mx_quant(x, dtype=dtype, scale_dtype=scale_dtype, group=group, pack=pack, name=self._op_name(name, "dynamic_mx_quant"))
        p, s = self._emit_values(b, (pair.payload, pair.scale), configure=configure)
        return QuantPair(payload=p, scale=s)

    def native_vector(
        self, inputs: tuple[tuple[PortName, TensorValue], ...] = (), *,
        family: OpFamilyId = _DEFAULT_ELEMENTWISE_FAMILY, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        reduce_axes: tuple[int, ...] = (), sharding_spec: Slot[SsaShardingFactor] = EMPTY_SLOT,
        native_call: Slot[NativeCallDeclaration] = EMPTY_SLOT, semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        extra_outputs: tuple[TensorGeometry, ...] = (), extra_deps: tuple[NodeId, ...] = (),
        name: str = "", accepts_strided: bool = False, stream: str = "",
        capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None,
    ) -> tuple[TensorValue, ...]:
        b = self.new_builder()
        outs = b.native_vector(
            inputs, family=family, output_dtype=output_dtype, reduce_axes=reduce_axes,
            sharding_spec=sharding_spec, native_call=native_call, semantics=semantics,
            extra_outputs=extra_outputs, extra_deps=extra_deps,
            name=self._op_name(name, family.value), accepts_strided=accepts_strided,
            shared_temporaries=self._merge_shared_temps(inputs), stream=stream, capture=capture,
        )
        return self._emit_values(b, outs, configure=configure)

    def vector_ssa(
        self, terms: tuple[VectorTermBinding, ...], inputs: tuple[tuple[PortName, TensorValue], ...], *,
        name: str = "", family: OpFamilyId = _DEFAULT_ELEMENTWISE_FAMILY,
        output_bindings: tuple[tuple[PortName, PortName], ...] = (),
        native_call: Slot[NativeCallDeclaration] = EMPTY_SLOT,
        situ: Slot[ActivationScalarSpec] = EMPTY_SLOT, compute_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        extra_deps: tuple[NodeId, ...] = (), control_deps: tuple[NodeId, ...] = (), stream: str = "",
        capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None,
    ) -> TensorValue:
        b = self.new_builder()
        out = b.vector_ssa(
            terms, inputs, name=self._op_name(name, "vector_ssa"), family=family, output_bindings=output_bindings,
            native_call=native_call, situ=situ,
            compute_dtype=compute_dtype, extra_deps=extra_deps, stream=stream,
            capture=capture, shared_temporaries=self._merge_shared_temps(inputs),
        )
        for dep in control_deps:
            b.add_control_dep(out, dep)
        return self._emit_values(b, (out,), configure=configure)[0]

    def moe_routing(
        self, x: TensorValue, *, kind: SsaMoeRoutingKind = "routing",
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_width: Slot[int] = EMPTY_SLOT,
        routing_spec: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT,
        extra_outputs: tuple[TensorGeometry, ...] = (),
        name: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None, primary_output: PortName = _DEFAULT_PORT_OUTPUT,
    ) -> tuple[TensorValue, ...]:
        b = self.new_builder()
        outs = b.moe_routing(
            x, kind=kind, output_dtype=output_dtype, output_width=output_width,
            routing_spec=routing_spec, extra_outputs=extra_outputs, primary_output=primary_output,
            name=self._op_name(name, kind), capture=capture,
        )
        return self._emit_values(b, outs, configure=configure)

    def moe_transport(
        self, x: TensorValue, *, kind: SsaMoeTransportKind, axis: Literal["ep", "tp", "dp"] = "ep",
        world_size: int = 1, stage: Literal["dispatch", "combine", "fused_dispatch_ffn_combine"] = "dispatch",
        output_rows: Slot[int] = EMPTY_SLOT, output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        family: Slot[OpFamilyId] = EMPTY_SLOT, dispatch_spec: Slot[MoeDispatchKernelSpec] = EMPTY_SLOT,
        megamoe_geometry: Slot[FusedExpertTransportGeometry] = EMPTY_SLOT,
        routing: Slot[RoutingRealizationContract] = EMPTY_SLOT,
        extra_outputs: tuple[TensorGeometry, ...] = (), extra_inputs: tuple[tuple[PortName, TensorValue], ...] = (),
        name: str = "", capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
        configure: _ConfigureOp | None = None,
    ) -> tuple[TensorValue, ...]:
        b = self.new_builder()
        outs = b.moe_transport(
            x, kind=kind, axis=axis, world_size=world_size, stage=stage,
            output_rows=output_rows, output_dtype=output_dtype, family=family,
            dispatch_spec=dispatch_spec, megamoe_geometry=megamoe_geometry, routing=routing,
            extra_outputs=extra_outputs, extra_inputs=extra_inputs,
            name=self._op_name(name, kind), capture=capture,
        )
        return self._emit_values(b, outs, configure=configure)

    def record_event(
        self, event_id: EventId, *, stream_id: StreamId, peer_stream_id: Slot[StreamId] = EMPTY_SLOT,
        control_deps: tuple[NodeId, ...] = (), name: str = "",
    ) -> NodeId:
        b = self.new_builder()
        nid = b.record_event(event_id, stream_id=stream_id, peer_stream_id=peer_stream_id, control_deps=control_deps, name=self._op_name(name, "record_event"))
        event, = b.emit_logical_nodes(configure=lambda spec: replace(spec, stream=""))
        self.append_finalized(event)
        return nid

    def wait_event(
        self, event_id: EventId, *, stream_id: StreamId, peer_stream_id: Slot[StreamId] = EMPTY_SLOT,
        control_deps: tuple[NodeId, ...] = (), name: str = "",
    ) -> NodeId:
        b = self.new_builder()
        nid = b.wait_event(event_id, stream_id=stream_id, peer_stream_id=peer_stream_id, control_deps=control_deps, name=self._op_name(name, "wait_event"))
        event, = b.emit_logical_nodes(configure=lambda spec: replace(spec, stream=""))
        self.append_finalized(event)
        return nid


@dataclass(frozen=True, slots=True)
class MoeDispatchPlan:
    """Pre-resolved MoE dispatch geometry, token partition, MC2 bundle, and AllGather policy."""

    decision: MoeTransportDecision
    eplb: EplbSlotGeometry
    ep_owner: int
    tokens: int
    dp_tokens: int
    partition: MoeEpTokenPartition
    group_rows: tuple[int, ...]
    routed_rows: int
    expected_active_experts: Slot[float]
    ep_routing: Slot[RoutingRealizationContract]
    assignment_ledger: Slot[ExpertAssignmentLedger]
    mc2_bundle: Mc2StagedSpecBundle | None
    scale_row_b: int
    quant_disp_dt: DTypeCode
    ag_sp: bool
    ag_group: int
    ag_axis: Literal["ep", "dp"]
    ag_tokens: int
    ag_quant: bool
    padded_ag_tokens: int
    force_eplb_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MoeAllgatherSetup:
    """Pre-gating AllGather outputs wired directly into gating and local pack."""

    disp_in: TensorValue
    gating_logits: TensorValue
    gating_tokens: int
    disp_scale: TensorValue | None
    scale_ag_id: str
    ag_quant: bool
    ag_group: int
    ag_axis: Literal["ep", "dp"]
    ag_sp_active: bool
    ag_quant_plan: LinearQuantPlan | None
    ag_op_ids: tuple[str, ...]


def _resolve_force_eplb_ledger(
    ctx: LayerBuildContext,
    eplb: EplbSlotGeometry,
    partition: MoeEpTokenPartition,
) -> Slot[ExpertAssignmentLedger]:
    rctx = ctx.replica_ctx
    rt = rctx.runtime
    if not eplb.force_eplb_active or rt.sharding_overrides.force_eplb_transport != CommKind.ALLGATHER.value:
        return EMPTY_SLOT
    par = rctx.scenario.parallel
    ep = par.ep
    experts = ctx.plan.num_experts
    top_k = ctx.plan.top_k
    toks = rctx.active_tokens
    if ep <= 1 or experts <= 0 or experts % ep != 0 or top_k <= 0 or toks <= 0:
        return EMPTY_SLOT
    if "policy" not in rt.routing or rt.routing["policy"] != RoutingPolicy.BALANCED.value:
        return EMPTY_SLOT
    owner = resolve_ep_owner(ep=par.ep, dp=par.dp, replica=rctx.replica)
    valid = (
        partition.valid_rows_by_rank
        if len(partition.valid_rows_by_rank) == ep
        else (toks,) * ep
    )
    allocated = (
        partition.allocated_rows_by_rank
        if len(partition.allocated_rows_by_rank) == ep
        else valid
    )
    if sum(valid) <= 0:
        return EMPTY_SLOT
    return expert_assignment_ledger(
        _force_eplb_ledger(
            experts,
            ep,
            top_k,
            allocated[owner],
            sum(valid),
            valid_by_rank=valid,
            allocated_by_rank=allocated,
            owner=owner,
        )
    )


def _rescale_rows_spec(spec: TensorSpec, new_rows: int) -> TensorSpec:
    if not spec.shape or spec.shape[0] == new_rows:
        return spec
    new_sh = (new_rows, *spec.shape[1:])
    elems = math.prod(new_sh)
    return replace(spec, shape=new_sh, logical_bytes=round(elems * dtype_bytes(spec.dtype.value)))


def _rescale_collective_output_rows(node: SsaOpSpec, target_rows: int) -> SsaOpSpec:
    if not node.logical_outputs or not node.logical_outputs[0].shape or node.logical_outputs[0].shape[0] == target_rows:
        return node
    new_outs = tuple(_rescale_rows_spec(s, target_rows) for s in node.logical_outputs)
    new_t_outs = tuple(
        replace(tg, shape=Slot.of((target_rows, *tg.shape.value[1:])))
        if tg.shape.present and len(tg.shape.value) >= 1 else tg
        for tg in node.ports.tensor_outputs
    )
    new_out_lay = (
        Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(new_outs[0].shape), storage_shape=Slot.of(new_outs[0].shape),
        ))
        if new_outs else node.ports.output_layout
    )
    return replace(
        node,
        logical_outputs=new_outs,
        ports=replace(node.ports, output_layout=new_out_lay, tensor_outputs=new_t_outs),
    )


def _build_mc2_bundle_for_plan(
    ctx: LayerBuildContext,
    *,
    eplb: EplbSlotGeometry,
    hidden: int,
    top_k: int,
    quant_disp_dt: DTypeCode,
    routed_qplan: LinearQuantPlan | None,
    partition: MoeEpTokenPartition,
    load: MoeEpLoadEstimate,
    ep_routing: Slot[RoutingRealizationContract],
) -> Mc2StagedSpecBundle:
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    mc2_v3 = rctx.scenario.stack_policy_bundle.moe.mc2_staged_uses_v3
    mc2_act_q: Literal["none", "dynamic_quant", "dynamic_mx_quant"] = (
        "none" if routed_qplan is None
        else ("dynamic_quant" if routed_qplan.act_quant_kind == ActivationQuant.STATIC_QUANT.value else routed_qplan.act_quant_kind)
    )
    mc2_global_bs = (
        0
        if (eplb.force_eplb_active or partition.valid_rows_by_rank != partition.allocated_rows_by_rank)
        else partition.local_allocated_tokens * ep
    )
    bundle = build_mc2_staged_bundle(
        mc2_uses_v3=mc2_v3, ep=ep, hidden=hidden, top_k=top_k,
        logical_experts=eplb.logical_experts, local_physical_experts=eplb.local_physical_experts,
        act_dtype=rctx.act_dtype,
        act_quant_kind=mc2_act_q,
        quant_act_dtype=quant_disp_dt,
        linear_method=routed_qplan.linear_method if routed_qplan is not None else "dense",
        is_mx=routed_qplan.is_mx if routed_qplan is not None else False,
        partition=partition, load=load,
        routing_contract=ep_routing.value if ep_routing.present else None,
        mc2_global_bs=mc2_global_bs,
    )
    if not mc2_v3:
        count_bytes = float(eplb.logical_experts * _INT32_BYTES) / float(ep)
        fwd_mat = tuple(
            tuple(val + count_bytes if s != d else 0.0 for d, val in enumerate(row))
            for s, row in enumerate(bundle.forward_phase.route_matrix_bytes)
        )
        return replace(bundle, forward_phase=replace(bundle.forward_phase, route_matrix_bytes=fwd_mat))
    if all(val == 0.0 for row in bundle.forward_phase.route_matrix_bytes for val in row):
        status_bytes = float(eplb.local_physical_experts * _MC2_V3_STATUS_REC_BYTES) / float(ep)
        fwd_mat = tuple(
            tuple(status_bytes if s != d else 0.0 for d in range(ep))
            for s in range(ep)
        )
        return replace(bundle, forward_phase=replace(bundle.forward_phase, route_matrix_bytes=fwd_mat))
    return bundle


def resolve_moe_dispatch_plan(
    ctx: LayerBuildContext,
    normed_rows: int,
    *,
    decision: MoeTransportDecision,
    eplb: EplbSlotGeometry,
    top_k: int,
    input_sharded: bool,
    routed_qplan: LinearQuantPlan | None = None,
    latent_width: int | None = None,
) -> MoeDispatchPlan:
    """Resolve MoE partition, load, MC2 bundle, and AllGather setup before emitting downstream ops."""
    rctx = ctx.replica_ctx
    par = rctx.scenario.parallel
    ep = par.ep
    active_tokens = rctx.active_tokens
    tokens = active_tokens if decision.mode == CommKind.ALLGATHER.value else normed_rows
    hidden = latent_width if latent_width is not None else rctx.model.hidden_size
    dp_tokens = sum(rctx.q_lens) if (par.tp > 1 and rctx.q_lens and sum(rctx.q_lens) > active_tokens) else active_tokens
    cap_padded, _ = select_capture_bucket(rctx.scenario.capture, rctx.step.phase, dp_tokens)
    raw_views = _normalized_request_views(rctx, dp_tokens)
    ep_owner = resolve_ep_owner(ep=par.ep, dp=par.dp, replica=rctx.replica)
    raw_routing_assumption = rctx.scenario.spec.workload.moe_routing_assumption
    routing_assumption: MoeRoutingAssumptionKind = (
        "probabilistic" if raw_routing_assumption is UNSET else raw_routing_assumption
    )
    raw_routing_phase = rctx.scenario.spec.workload.moe_routing_phase
    routing_phase = raw_routing_phase if is_set(raw_routing_phase) else 0
    # Each replica selects its own bucket before the EP exchange. A
    # remote lane's padded extent cannot be inferred from the local one.
    allocations: tuple[int, ...] = ()
    if par.dp > 1 and len(raw_views) == par.dp and rctx.scenario.capture.capture_mode != CaptureMode.EAGER.value:
        allocations = tuple(
            cap_padded if rep == rctx.replica else select_capture_bucket(
                rctx.scenario.capture, rctx.step.phase, sum(view.q_len for view in raw_views[rep] if not view.padding),
            )[0]
            for rep in range(par.dp)
        )
    partition = resolve_ep_token_partition(
        ep=ep, dp=par.dp, tp=par.tp, replica=rctx.replica,
        active_tokens=dp_tokens, capture_padded_tokens=cap_padded, views_by_replica=raw_views,
        input_sharded=input_sharded, allocated_dp_rows=allocations,
    )
    if decision.mode not in {CommKind.ALLGATHER, CommKind.LOCAL}:
        tokens = partition.local_allocated_tokens
    load = resolve_ep_load_estimate(
        model=rctx.model, plan=ctx.plan, schema_parallel=_schema_parallel(par), partition=partition,
        top_k=top_k, ep=ep, force_eplb_active=eplb.force_eplb_active,
        total_redundant_slots=eplb.total_redundant_slots,
        probabilistic_allowed=decision.mode in {CommKind.MC2_STAGED, CommKind.MEGAMOE, CommKind.ALLTOALL, CommKind.ALLGATHER},
        routing_assumption=routing_assumption,
        routing_phase=routing_phase,
        ep_rank=ep_owner,
        physical_experts=eplb.physical_experts,
    )
    ag_sp = decision.mode == CommKind.ALLGATHER.value and par.tp > 1 and par.sp
    ag_group = (ep if ag_sp else max(1, par.dp)) if decision.mode == CommKind.ALLGATHER.value else 1
    ag_axis: Literal["ep", "dp"] = "ep" if ag_sp else "dp"
    ag_tokens = tokens * ag_group if decision.mode == CommKind.ALLGATHER.value else tokens
    ag_quant = ag_sp and routed_qplan is not None and _prepare_quantized_rows(routed_qplan)
    active_ledger = load.allocation_ledger
    alloc_sum = (
        sum(partition.allocated_rows_by_rank)
        if partition.allocated_rows_by_rank
        else partition.global_valid_tokens
    )
    padded_ag_tokens = (
        max(alloc_sum, max(partition.allocated_rows_by_rank, default=0) * ep)
        if decision.mode == CommKind.ALLGATHER.value and partition.allocated_rows_by_rank
        else alloc_sum
    )
    peak_groups: tuple[int, ...] = ()
    if active_ledger is not None:
        group_rows = active_ledger.rank_expert_rows[ep_owner]
        routed_rows = sum(group_rows)
    else:
        routed_rows = load.received_rows if partition.global_valid_tokens > 0 else 0
        if decision.mode == CommKind.ALLTOALL.value and load.is_probabilistic:
            # AllToAll transfers actual assignments. A straggler bound is not
            # a receive count, especially when fewer slots than ranks exist.
            assignments = tuple(valid * top_k for valid in partition.valid_rows_by_rank)
            routed_rows = sum(uniform_incoming_rows(assignments, ep_owner))
        if decision.mode in {CommKind.MEGAMOE, CommKind.ALLTOALL, CommKind.ALLGATHER} and load.is_probabilistic:
            active_slots = max(1, min(eplb.local_physical_experts, math.ceil(load.expected_active_experts)))
            inactive = (0,) * (eplb.local_physical_experts - active_slots)
            if decision.mode == CommKind.ALLTOALL.value and partition.global_valid_tokens > 0:
                peak_groups = balanced_expert_rows(max(load.received_rows, routed_rows), active_slots) + inactive
            group_rows = balanced_expert_rows(routed_rows, active_slots) + inactive
        else:
            group_rows = () if load.is_probabilistic else balanced_expert_rows(routed_rows, eplb.local_physical_experts)
    exp_act = Slot.of(load.expected_active_experts) if load.is_probabilistic and decision.mode == CommKind.MC2_STAGED.value else EMPTY_SLOT
    ep_routing: Slot[RoutingRealizationContract] = (
        Slot.of(_build_ep_routing_impl(
            stage=ctx.stage, layer_idx=ctx.layer_idx, role=rctx.role, ep=ep,
            logical_experts=eplb.logical_experts, physical_experts=eplb.physical_experts,
            total_redundant_slots=eplb.total_redundant_slots, force_eplb_active=eplb.force_eplb_active,
            top_k=top_k, tokens=partition.local_allocated_tokens, group_rows=group_rows,
            verify_width=rctx.step.verify_width, ep_rank=ep_owner,
            source_ledger=active_ledger,
            valid_rank_tokens=partition.valid_rows_by_rank,
            allocated_rank_tokens=partition.allocated_rows_by_rank,
            padded_transport_tokens=padded_ag_tokens,
            is_probabilistic=load.is_probabilistic, peak_groups=peak_groups,
        ))
        if ep > 1 and (decision.mode in {CommKind.MEGAMOE, CommKind.ALLTOALL, CommKind.ALLGATHER} or not load.is_probabilistic) else EMPTY_SLOT
    )
    assign_ledger: Slot[ExpertAssignmentLedger] = (
        expert_assignment_ledger(active_ledger)
        if active_ledger is not None else EMPTY_SLOT
    )
    force_eplb_ledger = (
        assign_ledger if assign_ledger.present else _resolve_force_eplb_ledger(ctx, eplb, partition)
    )
    if routed_qplan is not None and routed_qplan.is_mx:
        scale_row_b = hidden // 32
    elif routed_qplan is not None and routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value:
        n_sc_grp = math.ceil(hidden / routed_qplan.activation_group_size) if routed_qplan.activation_group_size > 0 else 1
        scale_row_b = n_sc_grp * 4
    else:
        scale_row_b = 0
    quant_disp_dt = routed_qplan.quant_act_dtype if routed_qplan is not None else rctx.act_dtype
    mc2_bundle = (
        _build_mc2_bundle_for_plan(
            ctx, eplb=eplb, hidden=hidden, top_k=top_k, quant_disp_dt=quant_disp_dt,
            routed_qplan=routed_qplan, partition=partition, load=load, ep_routing=ep_routing,
        )
        if decision.mode == CommKind.MC2_STAGED.value else None
    )
    return MoeDispatchPlan(
        decision=decision, eplb=eplb, ep_owner=ep_owner, tokens=tokens, dp_tokens=dp_tokens,
        partition=partition, group_rows=group_rows, routed_rows=routed_rows,
        expected_active_experts=exp_act, ep_routing=ep_routing, assignment_ledger=assign_ledger,
        mc2_bundle=mc2_bundle, scale_row_b=scale_row_b, quant_disp_dt=quant_disp_dt,
        ag_sp=ag_sp, ag_group=ag_group, ag_axis=ag_axis, ag_tokens=ag_tokens,
        ag_quant=ag_quant, padded_ag_tokens=padded_ag_tokens, force_eplb_ledger=force_eplb_ledger,
    )


def _prepare_quantized_rows(plan: LinearQuantPlan) -> bool:
    # Block FP8 quantization belongs to the expert MLP. Only per-token
    # INT8 and MX activations have a scale plane in AllGather prepare.
    return plan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value or (
        plan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value and plan.quant_act_dtype == DTypeCode.INT8
        and plan.weight_dtype == DTypeCode.INT8
    )


def emit_moe_allgather_setup(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    hidden_src: TensorValue,
    router_logits_src: TensorValue,
    *,
    dplan: MoeDispatchPlan,
    routed_qplan: LinearQuantPlan | None,
    capture: Slot[PhysicalCaptureDeclaration],
) -> MoeAllgatherSetup:
    """Emit pre-gating AllGather setup (with optional pre-gather quant) in final single-pass form."""
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    decision = dplan.decision
    if decision.mode != CommKind.ALLGATHER.value:
        return MoeAllgatherSetup(
            disp_in=hidden_src,
            gating_logits=router_logits_src,
            gating_tokens=hidden_src.layout.shape[0],
            disp_scale=None,
            scale_ag_id="",
            ag_quant=False,
            ag_group=dplan.ag_group,
            ag_axis=dplan.ag_axis,
            ag_sp_active=False,
            ag_quant_plan=None,
            ag_op_ids=(),
        )
    if dplan.ag_group <= 1:
        g_tokens = dplan.ag_tokens if ep > 1 else hidden_src.layout.shape[0]
        return MoeAllgatherSetup(
            disp_in=hidden_src,
            gating_logits=router_logits_src,
            gating_tokens=g_tokens,
            disp_scale=None,
            scale_ag_id="",
            ag_quant=False,
            ag_group=dplan.ag_group,
            ag_axis=dplan.ag_axis,
            ag_sp_active=dplan.ag_sp,
            ag_quant_plan=None,
            ag_op_ids=(),
        )
    ag_tokens = dplan.ag_tokens
    if dplan.ag_sp and dplan.ag_quant and routed_qplan is not None:
        q_dt = routed_qplan.quant_act_dtype
        sc_dt = DTypeCode.FP8_E8M0 if routed_qplan.is_mx else routed_qplan.scale_dtype.value

        def _clear_input_bindings(node: SsaOpSpec) -> SsaOpSpec:
            return replace(node, ports=replace(node.ports, input_bindings=EMPTY_SLOT))

        q_pair = (
            emitter.dynamic_mx_quant(hidden_src, dtype=q_dt, scale_dtype=sc_dt, name="moe_input_quant", configure=_clear_input_bindings)
            if routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value
            else emitter.dynamic_quant(
                hidden_src, dtype=q_dt, scale_dtype=sc_dt,
                group=routed_qplan.activation_group_size, name="moe_input_quant", configure=_clear_input_bindings,
            )
        )

        def _finalize_hidden_q_ag(node: SsaOpSpec) -> SsaOpSpec:
            rescaled = _rescale_collective_output_rows(node, ag_tokens)
            return replace(
                rescaled,
                logical_attrs=replace(rescaled.logical_attrs, comm_dtype=Slot.of(q_dt)),
                quant=replace(rescaled.quant, input_format=Slot.of(q_dt), output_format=Slot.of(q_dt)),
                ports=replace(
                    rescaled.ports,
                    tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(q_dt), Slot.of(hidden_src.layout.shape)),),
                ),
            )

        disp_in = emitter.collective(
            q_pair.payload, kind="allgather", axis="ep", group_size=ep, dim=0,
            name="moe_hidden_gather", capture=capture, configure=_finalize_hidden_q_ag,
        )
        if disp_in.layout.shape[0] != ag_tokens:
            disp_in = replace(disp_in, layout=SchemaTensorLayout.contiguous((ag_tokens, disp_in.layout.shape[-1])))
        gating_logits = emitter.collective(
            router_logits_src, kind="allgather", axis="ep", group_size=ep, dim=0,
            name="moe_logits_gather", capture=capture,
        )
        disp_scale = emitter.collective(
            q_pair.scale, kind="allgather", axis="ep", group_size=ep, dim=0,
            name="moe_scale_gather", capture=capture,
        )
        return MoeAllgatherSetup(
            disp_in=disp_in,
            gating_logits=gating_logits,
            gating_tokens=gating_logits.layout.shape[0],
            disp_scale=disp_scale,
            scale_ag_id=f"{ctx.prefix}.moe_scale_gather",
            ag_quant=True,
            ag_group=dplan.ag_group,
            ag_axis=dplan.ag_axis,
            ag_sp_active=True,
            ag_quant_plan=routed_qplan,
            ag_op_ids=(f"{ctx.prefix}.moe_hidden_gather", f"{ctx.prefix}.moe_logits_gather"),
        )

    def _finalize_plain_ag(node: SsaOpSpec) -> SsaOpSpec:
        return node if dplan.ag_sp else _rescale_collective_output_rows(node, ag_tokens)

    ranks = tuple(range(dplan.ag_group)) if not dplan.ag_sp else ()
    disp_in = emitter.collective(
        hidden_src, kind="allgather", axis=dplan.ag_axis, group_size=dplan.ag_group, dim=0,
        ordered_group_ranks=ranks, name="moe_hidden_gather", capture=capture, configure=_finalize_plain_ag,
    )
    gating_logits = emitter.collective(
        router_logits_src, kind="allgather", axis=dplan.ag_axis, group_size=dplan.ag_group, dim=0,
        ordered_group_ranks=ranks, name="moe_logits_gather", capture=capture, configure=_finalize_plain_ag,
    )
    if not dplan.ag_sp:
        if disp_in.layout.shape[0] != ag_tokens:
            disp_in = replace(disp_in, layout=SchemaTensorLayout.contiguous((ag_tokens, disp_in.layout.shape[-1])))
        if gating_logits.layout.shape[0] != ag_tokens:
            gating_logits = replace(
                gating_logits,
                layout=SchemaTensorLayout.contiguous((ag_tokens, gating_logits.layout.shape[-1])),
            )
    return MoeAllgatherSetup(
        disp_in=disp_in,
        gating_logits=gating_logits,
        gating_tokens=ag_tokens if not dplan.ag_sp else gating_logits.layout.shape[0],
        disp_scale=None,
        scale_ag_id="",
        ag_quant=False,
        ag_group=dplan.ag_group,
        ag_axis=dplan.ag_axis,
        ag_sp_active=dplan.ag_sp,
        ag_quant_plan=None,
        ag_op_ids=(f"{ctx.prefix}.moe_hidden_gather", f"{ctx.prefix}.moe_logits_gather"),
    )


def _emit_local_permute(
    emitter: SinglePassFfnEmitter,
    x: TensorValue,
    routing_ids: TensorValue,
    *,
    tokens: int, hidden: int, routed_rows: int, eplb: EplbSlotGeometry,
    top_k: int, act_dtype: DTypeCode, use_v2: bool, name: str,
    capture: Slot[PhysicalCaptureDeclaration],
    configure: _ConfigureOp | None = None,
    quant_mode: Literal["none", "dynamic_int8", "dynamic_mxfp8"] = "none",
    input_scale: TensorValue | None = None,
    scale_output: Slot[TensorGeometry] = EMPTY_SLOT,
    capacity_rows: int = 0,
) -> tuple[TensorValue, TensorValue, MoeRoutingKernelSpec]:
    native_sym = (
        f"{cann_symbols.CANN_CALL_NAMESPACE}MoeInitRoutingV2" if use_v2 else cann_symbols.MoeInitRoutingV3
    )
    variant: Literal["moe_init_routing_v2", "moe_init_routing_v3"] = (
        "moe_init_routing_v2" if use_v2 else "moe_init_routing_v3"
    )
    pack_spec = MoeRoutingKernelSpec(
        variant=variant, tokens=tokens, hidden_size=hidden,
        num_experts=eplb.logical_experts, top_k=top_k,
        expert_range_start=eplb.expert_range_start, expert_range_end=eplb.expert_range_end,
        expert_tokens_num_type="count", dtype=x.dtype, output_dtype=act_dtype,
        quant_mode=quant_mode, has_input_scale=input_scale is not None,
    )
    pack_call = NativeCallDeclaration(
        native_kinds=(native_sym,),
        outputs=(
            TensorGeometry(PortName("output"), Slot.of(act_dtype), Slot.of((routed_rows, hidden))),
            TensorGeometry(PortName("inverse_indices"), Slot.of(DTypeCode.INT32), Slot.of((capacity_rows or routed_rows,))),
            TensorGeometry(PortName("expert_tokens_count"), Slot.of(DTypeCode.INT64), Slot.of((eplb.local_physical_experts,))),
            *scale_output.entries,
        ),
    )

    def _finalize_permute(node: SsaOpSpec) -> SsaOpSpec:
        patched = replace(
            node,
            quant=replace(node.quant, packed_layout=Slot.of("expert_grouped")),
            ports=replace(node.ports, topk_ids_producer=Slot.of(NodeId(routing_ids.producer))),
            execution=replace(
                node.execution,
                moe=replace(node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k)),
                kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(pack_spec))),
            ),
        )
        return configure(patched) if configure is not None else patched

    inputs = ((PortName("x"), x), (PortName("expert_idx"), routing_ids))
    outs = emitter.native_vector(
        (*inputs, (PortName("scale"), input_scale)) if input_scale is not None else inputs,
        family=make_op_family("routing"), native_call=Slot.of(pack_call),
        name=name, capture=capture, configure=_finalize_permute,
    )
    return outs[0], outs[1], pack_spec


def _emit_megamoe_dispatch(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    normed: TensorValue,
    routing_ids: TensorValue,
    routing_weights: TensorValue,
    *,
    dplan: MoeDispatchPlan,
    local_expert_inter: int,
    local_shared_inter: int,
    top_k: int,
    dispatch_dtype: DTypeCode,
    capture: Slot[PhysicalCaptureDeclaration],
    hidden: int,
    routed_qplan: LinearQuantPlan | None,
    megamoe_members: tuple[LogicalOpNode, ...],
    routed_quant_contract: Slot[OpQuantContract],
    num_shared_experts: int,
) -> MoeDispatchArtifacts:
    rctx = ctx.replica_ctx
    par = rctx.scenario.parallel
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    ep = par.ep
    decision, eplb, partition = dplan.decision, dplan.eplb, dplan.partition
    disp_op_id = f"{ctx.prefix}.unpack"
    comb_row_b = round(hidden * dtype_bytes(rctx.act_dtype.value))
    disp_row_b = round(hidden * dtype_bytes(dplan.quant_disp_dt.value)) + dplan.scale_row_b
    link_rows = max(1, partition.local_allocated_tokens * top_k)
    disp_remote = float(link_rows * disp_row_b) * float(ep - 1) / float(ep)
    comb_remote = float(link_rows * comb_row_b) * float(ep - 1) / float(ep)
    raw_is_prob = dplan.ep_routing.present and dplan.ep_routing.value.routing_policy == RoutingPolicy.BALANCED.value
    raw_assumption = rctx.scenario.spec.workload.moe_routing_assumption
    is_prob = dplan.assignment_ledger.present is False and raw_is_prob and (
        raw_assumption is UNSET or raw_assumption == RoutingPolicy.PROBABILISTIC.value
    )
    mega_routing = (
        Slot.of(replace(dplan.ep_routing.value, ordered_routes=(), uniform_source_assignments=()))
        if is_prob else dplan.ep_routing
    )
    base_geo = MoeTransportGeometry(
        kind=Slot.of("fused_dispatch_ffn_combine"), role=Slot.of("mc2"),
        ep_rank=Slot.of(dplan.ep_owner), world_size=Slot.of(ep),
        logical_rows=Slot.of(dplan.tokens), physical_rows=Slot.of(dplan.tokens),
        width=Slot.of(hidden), top_k=Slot.of(top_k), row_bytes=Slot.of(disp_row_b),
        effective_enable_fused_mc2=Slot.of(decision.effective_fused_mc2),
    )
    is_w4a8_msd = (
        moe_policy.a3_w4a8_msd_grouped_down_eligible
        and routed_qplan is not None
        and routed_qplan.quant_act_dtype == DTypeCode.INT8
        and routed_qplan.weight_dtype == DTypeCode.INT4
    )
    fused_geo = FusedExpertTransportGeometry(
        base=base_geo, intermediate=local_expert_inter,
        shared_intermediate=local_shared_inter if decision.fuse_shared_expert else 0,
        routed_rows=float(dplan.routed_rows), dispatch_link_bytes=disp_remote, combine_link_bytes=comb_remote,
        gmm1_msd_w4a8=is_w4a8_msd, gmm2_msd_w4a8=is_w4a8_msd,
    )
    mega_spec = MoeDispatchKernelSpec(
        variant="megamoe_fused", stage="fused_dispatch_ffn_combine",
        routing=mega_routing, tokens=dplan.tokens, hidden_size=hidden,
        intermediate_size=local_expert_inter, dtype=rctx.act_dtype,
        dispatch_dtype=dispatch_dtype, combine_dtype=rctx.act_dtype,
        fused_mc2_mode=decision.effective_fused_mc2, top_k=top_k,
        dispatch_link_bytes=disp_remote, combine_link_bytes=comb_remote,
        local_expert_rows=Slot.of(dplan.routed_rows),
        activation_scale_bytes=dplan.routed_rows * dplan.scale_row_b,
        activation_scale_bytes_per_row=Slot.of(dplan.scale_row_b) if dplan.scale_row_b > 0 else EMPTY_SLOT,
    )
    shared_views: tuple[TensorGeometry, ...] = (
        (TensorGeometry(PortName("shared_gate")), TensorGeometry(PortName("shared_up")), TensorGeometry(PortName("shared_down")))
        if decision.fuse_shared_expert else ()
    )
    member_ids = tuple(m.op_id for m in megamoe_members)

    def _finalize_mega(node: SsaOpSpec) -> SsaOpSpec:
        base_abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
        eff_q = routed_quant_contract.value if routed_quant_contract.present else node.quant
        if (
            moe_policy.a3_w4a8_msd_grouped_down_eligible
            and eff_q.weight_dtype == Slot.of(DTypeCode.INT4)
            and eff_q.input_format == Slot.of(DTypeCode.INT8)
        ):
            eff_q = replace(
                eff_q,
                compute_dtype=Slot.of(DTypeCode.INT4),
                compute_format=Slot.of(DTypeCode.INT4),
                linear_method=Slot.of("w4a8"),
            )
        bf16_dfc_call = (
            Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(DISPATCH_FFN_COMBINE_BF16),
                native_kinds=(DISPATCH_FFN_COMBINE_BF16,),
                source=Slot.of(_DISPATCH_FFN_BF16_SOURCE),
            ))
            if (
                moe_policy.supports_megamoe_level1_bf16
                and decision.effective_fused_mc2 == 1
                and eff_q.weight_dtype == Slot.of(DTypeCode.BF16)
            )
            else node.execution.lowering.native_call
        )
        return replace(
            node, quant=eff_q, contraction_members=megamoe_members,
            logical_attrs=replace(
                node.logical_attrs,
                abi=Slot.of(replace(base_abi, comm_stage=Slot.of("fused_dispatch_ffn_combine"))),
                enable_fused_mc2=Slot.of(decision.effective_fused_mc2), megamoe_geometry_eligible=Slot.of(True),
                ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(eplb.logical_experts),
                shared_experts_per_rank=(Slot.of(num_shared_experts) if decision.fuse_shared_expert else EMPTY_SLOT),
                source_views=(*node.logical_attrs.source_views, *shared_views),
            ),
            execution=replace(
                node.execution,
                lowering=replace(node.execution.lowering, native_call=bf16_dfc_call),
                fusion=replace(node.execution.fusion, fusion_semantic_ids=member_ids or node.execution.fusion.fusion_semantic_ids),
                moe=replace(
                    node.execution.moe, num_experts=Slot.of(eplb.logical_experts), top_k=Slot.of(top_k),
                    fused_mc2_level=Slot.of(decision.effective_fused_mc2), megamoe_geometry=Slot.of(fused_geo),
                    routing_realization=mega_routing, ffn_category=Slot.of("routed_expert"),
                ),
            ),
        )

    fused_out = emitter.moe_transport(
        normed, kind="megamoe", axis="ep", world_size=ep, stage="fused_dispatch_ffn_combine",
        output_rows=Slot.of(dplan.tokens), family=Slot.of(make_op_family("megamoe")),
        dispatch_spec=Slot.of(mega_spec), megamoe_geometry=Slot.of(fused_geo), routing=mega_routing,
        extra_inputs=((PortName("expert_ids"), routing_ids), (PortName("routing_weights"), routing_weights)),
        name="unpack", capture=capture, configure=_finalize_mega,
    )[0]
    return MoeDispatchArtifacts(
        decision, eplb, fused_out, dplan.group_rows, mega_routing, None, None, None,
        disp_op_id, (), fused_out, Slot.of(fused_geo), decision.effective_fused_mc2, dplan.partition,
        assignment_ledger=dplan.assignment_ledger, force_eplb_ledger=dplan.force_eplb_ledger,
    )


def _emit_mc2_staged_dispatch(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    normed: TensorValue,
    routing_ids: TensorValue,
    *,
    dplan: MoeDispatchPlan,
    top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
) -> MoeDispatchArtifacts:
    assert dplan.mc2_bundle is not None
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    decision, eplb, partition, bundle = dplan.decision, dplan.eplb, dplan.partition, dplan.mc2_bundle
    mc2_v3 = rctx.scenario.stack_policy_bundle.moe.mc2_staged_uses_v3
    disp_op_id = f"{ctx.prefix}.dispatch"
    extra_list: list[TensorGeometry] = []
    if bundle.scale_dtype.present:
        sc_cap_shape = (bundle.capacity_rows, *bundle.scale_shape[1:]) if bundle.scale_shape else (bundle.capacity_rows,)
        sc_lay = TensorLayoutDeclaration(shape=Slot.of(bundle.scale_shape), storage_shape=Slot.of(sc_cap_shape))
        extra_list.append(TensorGeometry(PortName("activation_scales"), bundle.scale_dtype, Slot.of(bundle.scale_shape), layout=Slot.of(sc_lay)))
    assist_port = PortName("assist_info_for_combine" if mc2_v3 else "assist_info")
    counts_port = PortName("ep_recv_counts" if mc2_v3 else "ep_send_counts")
    extra_list.extend((
        TensorGeometry(assist_port, Slot.of(DTypeCode.INT32), Slot.of((bundle.assist_words,))),
        TensorGeometry(PortName("expert_token_nums"), Slot.of(DTypeCode.INT64), Slot.of((eplb.local_physical_experts,))),
        TensorGeometry(counts_port, Slot.of(DTypeCode.INT32), Slot.of((ep * eplb.local_physical_experts,))),
    ))
    if not mc2_v3:
        extra_list.append(TensorGeometry(PortName("tp_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((1,))))
    extra_list.append(TensorGeometry(PortName("expand_scales"), Slot.of(DTypeCode.FP32), Slot.of((bundle.capacity_rows,))))

    def _finalize_mc2_disp(node: SsaOpSpec) -> SsaOpSpec:
        patched = bind_mc2_staged_node_contracts(
            node, ep=ep, ep_rank=dplan.ep_owner, top_k=top_k, num_experts=eplb.logical_experts,
            native_sym=decision.mc2_dispatch_native, comm_stage="dispatch",
            bundle=bundle, act_dtype=rctx.act_dtype, partition=partition,
        )
        prim_nm = patched.logical_outputs[0].name if patched.logical_outputs else "output"
        width_d = patched.logical_outputs[0].shape[-1] if patched.logical_outputs and len(patched.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
        recv_r = patched.logical_outputs[0].shape[0] if patched.logical_outputs else 1
        patched = with_capacity_outputs(patched, bundle.capacity_rows, expand_ports=frozenset({prim_nm, "activation_scales"}))
        mat_d = replace(
            patched.execution.matrix.value_or(MatrixExecutionDeclaration()),
            matrix_capacity_rows=Slot.of(bundle.capacity_rows),
            matrix_input_capacity_shape=Slot.of((partition.local_allocated_tokens, width_d)),
            matrix_output_capacity_shape=Slot.of((bundle.capacity_rows, width_d)),
        )
        route_d = replace(
            patched.execution.moe.moe_route.value_or(MoeTransportGeometry()),
            logical_rows=Slot.of(partition.local_allocated_tokens),
            physical_rows=Slot.of(bundle.capacity_rows),
            top_k=Slot.of(top_k),
            width=Slot.of(width_d),
        )
        return replace(
            patched,
            execution=replace(
                patched.execution,
                matrix=Slot.of(mat_d),
                token_work=replace(patched.execution.token_work, expected_rows=Slot.of(float(recv_r))),
                moe=replace(patched.execution.moe, ffn_role=Slot.of("expert_dispatch"), moe_route=Slot.of(route_d)),
            ),
        )

    disp_outs = emitter.moe_transport(
        normed, kind="mc2_protocol", axis="ep", world_size=ep, stage="dispatch",
        output_rows=Slot.of(dplan.routed_rows), output_dtype=Slot.of(bundle.payload_dtype),
        family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=EMPTY_SLOT,
        extra_inputs=((PortName("expert_ids"), routing_ids),),
        extra_outputs=tuple(extra_list), name="dispatch", capture=capture,
        configure=_finalize_mc2_disp,
    )
    by_out = {val.output: val for val in disp_outs[1:]}
    meta_ports = tuple(
        (pname, by_out[pname.value])
        for pname in (assist_port, counts_port, PortName("expand_scales"))
        if pname.value in by_out
    )
    return MoeDispatchArtifacts(
        decision=decision, eplb=eplb, expert_in=disp_outs[0], group_rows=dplan.group_rows, ep_routing=dplan.ep_routing,
        local_inverse_idx=None, gathered_weights=None, local_pack_spec=None,
        dispatch_op_id=disp_op_id, allgather_op_ids=(), fused_output=None,
        megamoe_geometry=EMPTY_SLOT, megamoe_level=0, partition=partition,
        expected_active_experts=dplan.expected_active_experts, mc2_bundle=bundle, mc2_meta_ports=(*meta_ports, (PortName("expert_ids"), routing_ids)),
        dispatch_quantized=bundle.dispatch_quant != QuantPreset.NONE.value,
        dispatch_scale=by_out["activation_scales"] if bundle.scale_dtype.present else None,
        assignment_ledger=dplan.assignment_ledger, force_eplb_ledger=dplan.force_eplb_ledger,
    )


_ScaleGeom: TypeAlias = tuple[
    Slot[DTypeCode], tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()], int, int,
]


def _compute_dispatch_scale_geom(
    qplan: LinearQuantPlan, routed_rows: int, hidden: int, scale_row_b: int,
) -> _ScaleGeom:
    sc_dt = Slot.of(DTypeCode.FP8_E8M0 if qplan.is_mx else qplan.scale_dtype.value)
    if qplan.is_mx:
        sc_sh: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = (routed_rows, hidden // 64, 2)
        sc_grp = 32
    elif qplan.activation_group_size > 0:
        sc_sh, sc_grp = (routed_rows, math.ceil(hidden / qplan.activation_group_size)), qplan.activation_group_size
    else:
        sc_sh, sc_grp = (routed_rows,), hidden
    return sc_dt, sc_sh, sc_grp, routed_rows * scale_row_b


def _emit_allgather_dispatch(
    ctx: LayerBuildContext, emitter: SinglePassFfnEmitter, normed: TensorValue, routing_ids: TensorValue,
    routing_weights: TensorValue, *, dplan: MoeDispatchPlan, routed_qplan: LinearQuantPlan | None,
    ag_setup: MoeAllgatherSetup | None, hidden: int, top_k: int, capture: Slot[PhysicalCaptureDeclaration],
) -> MoeDispatchArtifacts:
    rctx, decision, eplb, partition, routed_rows = ctx.replica_ctx, dplan.decision, dplan.eplb, dplan.partition, dplan.routed_rows
    ag_sp = ag_setup.ag_sp_active if ag_setup is not None else dplan.ag_sp
    ag_group = ag_setup.ag_group if ag_setup is not None else dplan.ag_group
    ag_axis = ag_setup.ag_axis if ag_setup is not None else dplan.ag_axis
    ag_op_ids = ag_setup.ag_op_ids if ag_setup is not None else ()
    ag_quant = ag_setup.ag_quant if ag_setup is not None else dplan.ag_quant
    eff_qplan = ag_setup.ag_quant_plan if (ag_setup is not None and ag_setup.ag_quant_plan is not None) else routed_qplan
    scale_in = ag_setup.disp_scale if ag_setup is not None else None
    if ag_quant != (scale_in is not None):
        raise ModelingError("allgather_prepare_scale_mismatch")
    # Without a prepare scale, InitRouting quantizes only the selected
    # local rows. Unscaled FP4 and block FP8 are quantized in the MLP.
    mode: Literal["none", "dynamic_int8", "dynamic_mxfp8"] = "none"
    if not ag_quant and eff_qplan is not None:
        if eff_qplan.act_quant_kind == ActivationQuant.DYNAMIC_QUANT.value and eff_qplan.quant_act_dtype == DTypeCode.INT8:
            mode = "dynamic_int8"
        elif eff_qplan.is_mx and eff_qplan.quant_act_dtype == DTypeCode.FP8_E4M3:
            mode = "dynamic_mxfp8"
    quantized = ag_quant or mode != CommKind.NONE.value
    pack_dt = eff_qplan.quant_act_dtype if quantized and eff_qplan is not None else rctx.act_dtype
    pack_name = "pack" if ag_quant else "dispatch"
    ag_disp_id = f"{ctx.prefix}.{pack_name}"
    ag_sc_dt, ag_sc_sh, ag_sc_grp, ag_sc_b = (
        _compute_dispatch_scale_geom(eff_qplan, routed_rows, hidden, dplan.scale_row_b)
        if quantized and eff_qplan is not None else (Slot[DTypeCode].empty(), (), 0, 0)
    )
    scale_output = (
        Slot.of(TensorGeometry(PortName("activation_scales"), ag_sc_dt, Slot.of(ag_sc_sh)))
        if ag_sc_dt.present else EMPTY_SLOT
    )
    capacity = dplan.ag_tokens * top_k

    def _finalize_ag_perm(node: SsaOpSpec) -> SsaOpSpec:
        moe = replace(node.execution.moe, routing_realization=dplan.ep_routing, ffn_role=Slot.of("expert_dispatch"))
        operands = node.execution.operands
        ports, quant = node.ports, node.quant
        if scale_in is not None:
            operands = Slot.of(replace(
                operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=Slot.of(NodeId(scale_in.producer)),
            ))
            ports = replace(ports, payload_producer=Slot.of(NodeId(normed.producer)))
        if ag_sc_dt.present:
            quant = replace(
                quant, input_format=Slot.of(normed.dtype), output_format=Slot.of(pack_dt),
                activation_scale_format=Slot.of(parse_scale_format(ag_sc_dt.value.value)),
                activation_scale_shape=Slot.of(ag_sc_sh), activation_scale_bytes=Slot.of(float(ag_sc_b)),
                activation_group_size=Slot.of(ag_sc_grp),
            )
        patched = replace(node, execution=replace(node.execution, moe=moe, operands=operands), ports=ports, quant=quant)
        return with_capacity_outputs(patched, capacity, expand_ports=frozenset({"output", "activation_scales"}))

    expert_in, inv_idx, pack_spec = _emit_local_permute(
        emitter, normed, routing_ids, tokens=dplan.ag_tokens, hidden=hidden, routed_rows=routed_rows,
        eplb=eplb, top_k=top_k, act_dtype=pack_dt, use_v2=decision.use_v2_local_routing,
        name=pack_name, capture=capture, configure=_finalize_ag_perm,
        quant_mode=mode, input_scale=scale_in, scale_output=scale_output, capacity_rows=capacity,
    )
    return MoeDispatchArtifacts(
        decision, eplb, expert_in, dplan.group_rows, dplan.ep_routing, inv_idx, routing_weights, pack_spec,
        ag_disp_id, ag_op_ids, None, EMPTY_SLOT, 0, partition, dispatch_quantized=quantized,
        dispatch_scale_dtype=ag_sc_dt, dispatch_scale_shape=ag_sc_sh, dispatch_scale_bytes=ag_sc_b, dispatch_scale_group=ag_sc_grp,
        allgather_axis=ag_axis, allgather_group=ag_group, allgather_sp_active=ag_sp,
        allgather_quant_plan=eff_qplan if ag_quant else None, assignment_ledger=dplan.assignment_ledger, force_eplb_ledger=dplan.force_eplb_ledger,
    )


_HISTC_SIG = lookup_abi_signature("HistogramV2")
_HISTC_ABI_ID: str = _HISTC_SIG.abi_id if _HISTC_SIG is not None else "HistogramV2"
_REPEAT_INTERLEAVE_SIG = lookup_abi_signature("RepeatInterleave")
_REPEAT_INTERLEAVE_ABI_ID: str = _REPEAT_INTERLEAVE_SIG.abi_id if _REPEAT_INTERLEAVE_SIG is not None else "RepeatInterleave"


def _emit_alltoallv_preprocess(
    emitter: SinglePassFfnEmitter, routing_ids: TensorValue, *, ep: int, local_experts: int,
    routed_rows: int, capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue | None]:
    """Emit TokenDispatcherWithAll2AllV metadata ops: Histc -> ReduceSum -> AllGather -> ReduceSum -> RepeatInterleave."""
    hist_sh = (ep, local_experts)
    hist_call = NativeCallDeclaration(
        abi_id=Slot.of(_HISTC_ABI_ID), native_kinds=("HistogramV2",),
        inputs=(TensorGeometry(PortName("self"), Slot.of(routing_ids.dtype), Slot.of(routing_ids.layout.shape)),),
        outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT64), Slot.of(hist_sh)),),
    )
    local_hist = emitter.native_vector(((PortName("self"), routing_ids),), family=make_op_family("histogram"), output_dtype=Slot.of(DTypeCode.INT64), native_call=Slot.of(hist_call), name="alltoallv_histc", capture=capture)[0]
    in_sum_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.ReduceSum), native_kinds=("ReduceSum",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT64), Slot.of(hist_sh)),),
        outputs=(TensorGeometry(PortName("send_counts"), Slot.of(DTypeCode.INT64), Slot.of((ep,))),),
    )
    input_splits = emitter.native_vector(((PortName("x"), local_hist),), family=make_op_family("reduce"), output_dtype=Slot.of(DTypeCode.INT64), reduce_axes=(1,), native_call=Slot.of(in_sum_call), name="alltoallv_input_splits", capture=capture)[0]
    if ep > 1:
        global_hist = emitter.collective(local_hist, kind="allgather", axis="ep", group_size=ep, dim=0, name="moe_histogram_gather", capture=capture)
        local_expert_hist = emitter.materialize_view(
            replace(global_hist, layout=SchemaTensorLayout.contiguous(hist_sh)), name="alltoallv_local_expert_counts",
            configure=lambda n: replace(n, semantic_kind="barrier", semantics=EMPTY_SLOT, ports=replace(n.ports, materialization=Slot.of("view"), input_bindings=EMPTY_SLOT, materialized=EMPTY_SLOT, affine_realizations=()), execution=replace(n.execution, lowering=replace(n.execution.lowering, launch_count=Slot.of(0)))),
        )
    else:
        local_expert_hist = local_hist
    out_sum_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.ReduceSum), native_kinds=("ReduceSum",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT64), Slot.of(hist_sh)),),
        outputs=(TensorGeometry(PortName("recv_counts"), Slot.of(DTypeCode.INT64), Slot.of((ep,))),),
    )
    output_splits = emitter.native_vector(((PortName("x"), local_expert_hist),), family=make_op_family("reduce"), output_dtype=Slot.of(DTypeCode.INT64), reduce_axes=(1,), native_call=Slot.of(out_sum_call), name="alltoallv_output_splits", capture=capture)[0]
    exp_sum_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.ReduceSum), native_kinds=("ReduceSum",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT64), Slot.of(hist_sh)),),
        outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT64), Slot.of((local_experts,))),),
    )
    expert_tokens = emitter.native_vector(((PortName("x"), local_expert_hist),), family=make_op_family("reduce"), output_dtype=Slot.of(DTypeCode.INT64), reduce_axes=(0,), native_call=Slot.of(exp_sum_call), name="alltoallv_expert_tokens", capture=capture)[0]
    repeat_idx: TensorValue | None = None
    if local_experts > 1:
        rep_call = NativeCallDeclaration(
            abi_id=Slot.of(_REPEAT_INTERLEAVE_ABI_ID), native_kinds=("RepeatInterleave",),
            inputs=(TensorGeometry(PortName("repeats"), Slot.of(DTypeCode.INT64), Slot.of(hist_sh)),),
            outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))),),
        )
        repeat_idx = emitter.native_vector(((PortName("repeats"), local_expert_hist),), family=make_op_family("index_select"), output_dtype=Slot.of(DTypeCode.INT32), native_call=Slot.of(rep_call), name="alltoallv_repeat_interleave", capture=capture)[0]
    return input_splits, output_splits, expert_tokens, repeat_idx


def _emit_ep_collective_dispatch(
    ctx: LayerBuildContext, emitter: SinglePassFfnEmitter, normed: TensorValue, routing_ids: TensorValue,
    *, dplan: MoeDispatchPlan, routed_qplan: LinearQuantPlan | None, local_expert_inter: int,
    hidden: int, top_k: int, capture: Slot[PhysicalCaptureDeclaration], disp_op_id: str,
) -> MoeDispatchArtifacts:
    rctx, ep = ctx.replica_ctx, ctx.replica_ctx.scenario.parallel.ep
    decision, eplb, partition, routed_rows = dplan.decision, dplan.eplb, dplan.partition, dplan.routed_rows
    kind_lit: Literal["alltoall", "alltoallv"] = "alltoallv" if decision.mode == CommKind.ALLTOALLV.value else "alltoall"
    var_lit: Literal["moe_alltoall", "moe_alltoallv", "moe_ep_alltoall_low_latency"] = (
        "moe_alltoallv" if decision.mode == CommKind.ALLTOALLV.value else ("moe_ep_alltoall_low_latency" if decision.mode == CommKind.EP_ALLTOALL.value else "moe_alltoall")
    )
    transport_by_mode: dict[MoeTransportMode, MoeTransportKind] = {"alltoall": "alltoall", "alltoallv": "alltoallv", "ep_alltoall": "ep_alltoall", "allgather": "allgather"}
    a2a_in, a2a_inv, a2a_pack = normed, None, None
    disp_quant, a2a_sc_b, a2a_sc_grp, a2a_sc_dt = False, 0, 0, Slot[DTypeCode].empty()
    a2a_sc_sh: tuple[int, int, int] | tuple[int, int] | tuple[int] | tuple[()] = ()
    a2a_extra_outs: tuple[TensorGeometry, ...] = ()
    disp_extra_ins: tuple[tuple[PortName, TensorValue], ...] = ((PortName("routing"), routing_ids),)
    repeat_idx: TensorValue | None = None
    expert_tokens_op_id = ""
    if decision.mode == CommKind.ALLTOALLV.value:
        in_splits, out_splits, expert_tokens, repeat_idx = _emit_alltoallv_preprocess(
            emitter, routing_ids, ep=ep, local_experts=eplb.local_physical_experts, routed_rows=routed_rows, capture=capture,
        )
        disp_extra_ins = ((PortName("send_counts"), in_splits), (PortName("recv_counts"), out_splits))
        expert_tokens_op_id = expert_tokens.producer
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV}:
        packed, a2a_inv, a2a_pack = _emit_local_permute(emitter, normed, routing_ids, tokens=partition.local_allocated_tokens, hidden=hidden, routed_rows=partition.local_valid_tokens * top_k, eplb=eplb, top_k=top_k, act_dtype=rctx.act_dtype, use_v2=decision.use_v2_local_routing, name="pack", capture=capture)
        a2a_in = packed
        if decision.mode == CommKind.ALLTOALL.value:
            disp_extra_ins = ()
        if routed_qplan is not None and routed_qplan.act_quant_kind != ActivationQuant.NONE.value:
            a2a_sc_dt, a2a_sc_sh, a2a_sc_grp, a2a_sc_b = _compute_dispatch_scale_geom(routed_qplan, routed_rows, hidden, dplan.scale_row_b)
            disp_quant = True
            a2a_extra_outs = (TensorGeometry(PortName("activation_scales"), a2a_sc_dt, Slot.of(a2a_sc_sh)),)

            def _finalize_pack_q(node: SsaOpSpec) -> SsaOpSpec:
                if not routed_qplan.is_mx and a2a_sc_grp > 0 and node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 and a2a_sc_grp < node.logical_outputs[0].shape[-1]:
                    return replace(node, logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT)))
                return node

            q_pair = (
                emitter.dynamic_mx_quant(packed, dtype=routed_qplan.quant_act_dtype, scale_dtype=DTypeCode.FP8_E8M0, name="pack_quant")
                if routed_qplan.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value
                else emitter.dynamic_quant(packed, dtype=routed_qplan.quant_act_dtype, scale_dtype=routed_qplan.scale_dtype.value, group=routed_qplan.activation_group_size, name="pack_quant", configure=_finalize_pack_q)
            )
            a2a_in = q_pair.payload

    disp_spec = MoeDispatchKernelSpec(variant=var_lit, stage="dispatch", routing=dplan.ep_routing, tokens=partition.local_allocated_tokens, hidden_size=hidden, intermediate_size=local_expert_inter, dtype=rctx.act_dtype, dispatch_dtype=dplan.quant_disp_dt, combine_dtype=rctx.act_dtype, top_k=top_k, activation_scale_bytes=routed_rows * dplan.scale_row_b, activation_scale_bytes_per_row=Slot.of(dplan.scale_row_b) if dplan.scale_row_b > 0 else EMPTY_SLOT)

    def _finalize_a2a_disp(node: SsaOpSpec) -> SsaOpSpec:
        patched_a2a = bind_ep_collective_node_contracts(node, ep=ep, top_k=top_k, num_experts=eplb.logical_experts, transport_kind=transport_by_mode[decision.mode], comm_stage="dispatch", ep_routing=dplan.ep_routing, scale_dtype=a2a_sc_dt, scale_shape=a2a_sc_sh, scale_bytes=a2a_sc_b, scale_group=a2a_sc_grp)
        return replace(patched_a2a, execution=replace(patched_a2a.execution, moe=replace(patched_a2a.execution.moe, ffn_role=Slot.of("expert_dispatch"))))

    a2a_outs = emitter.moe_transport(
        a2a_in, kind=kind_lit, axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows),
        output_dtype=Slot.of(dplan.quant_disp_dt) if disp_quant else EMPTY_SLOT, family=Slot.of(make_op_family(kind_lit)),
        dispatch_spec=Slot.of(disp_spec), extra_inputs=disp_extra_ins,
        extra_outputs=a2a_extra_outs, name="dispatch", capture=capture, configure=_finalize_a2a_disp,
    )
    expert_in, a2a_scale = a2a_outs[0], a2a_outs[1] if (disp_quant and len(a2a_outs) > 1) else None
    reorder_op_id, reorder_inv = "", None
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV} and eplb.local_physical_experts > 1:
        reorder_dt = dplan.quant_disp_dt if disp_quant else rctx.act_dtype
        reorder_inputs: tuple[tuple[PortName, TensorValue], ...] = (
            ((PortName("x"), a2a_outs[0]), (PortName("activation_scales"), a2a_scale))
            if (disp_quant and a2a_scale is not None) else ((PortName("x"), a2a_outs[0]),)
        )
        reorder_out_geos: tuple[TensorGeometry, ...] = (
            TensorGeometry(PortName("output"), Slot.of(reorder_dt), Slot.of((routed_rows, hidden))),
            TensorGeometry(PortName("inverse_reorder_map"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))),
            *((TensorGeometry(PortName("activation_scales"), a2a_sc_dt, Slot.of(a2a_sc_sh)),) if (disp_quant and a2a_scale is not None) else ()),
        )

        def _finalize_reorder(node: SsaOpSpec) -> SsaOpSpec:
            r_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            r_width = node.logical_outputs[0].shape[-1] if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
            r_dt = node.logical_outputs[0].dtype if node.logical_outputs else rctx.act_dtype
            bindings = [PortBindingRecord(NodeId(disp_op_id), PortName("output"))]
            r_q = replace(node.quant, payload_dtype=Slot.of(r_dt), input_format=Slot.of(r_dt), output_format=Slot.of(r_dt))
            if disp_quant and a2a_sc_dt.present:
                bindings.append(PortBindingRecord(NodeId(disp_op_id), PortName("activation_scales")))
                r_q = replace(r_q, activation_scale_format=Slot.of(parse_scale_format(a2a_sc_dt.value.value)), activation_scale_shape=Slot.of(a2a_sc_sh), activation_scale_bytes=Slot.of(float(a2a_sc_b)), activation_group_size=Slot.of(a2a_sc_grp or r_width))
            r_ctrl = (*node.control_deps, repeat_idx.producer) if (repeat_idx is not None and repeat_idx.producer not in node.control_deps) else node.control_deps
            r_ops = OperandExecutionDeclaration(inverse_index_dtype=Slot.of(DTypeCode.INT32), inverse_index_bytes=Slot.of(r_rows * _INT32_BYTES), activation_scale_producer=Slot.of(NodeId(disp_op_id)) if disp_quant else EMPTY_SLOT)
            return replace(
                node, data_deps=(disp_op_id,), control_deps=r_ctrl, input_producers=(), quant=r_q,
                sharding=OpShardingContract(local_experts=Slot.of(eplb.local_physical_experts)),
                ports=replace(node.ports, payload_producer=Slot.of(NodeId(disp_op_id)), input_bindings=Slot.of(tuple(bindings)), tensor_inputs=(TensorGeometry(PortName("expert_ids"), Slot.of(DTypeCode.INT32), Slot.of((r_rows,))),)),
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT), moe=replace(node.execution.moe, ffn_role=Slot.of("receive_reorder")), operands=Slot.of(r_ops), token_work=replace(node.execution.token_work, payload_rows=Slot.of(r_rows), row_elements=Slot.of(r_width))),
            )

        reorder_outs = emitter.native_vector(reorder_inputs, family=make_op_family("routing"), output_dtype=Slot.of(reorder_dt), native_call=Slot.of(NativeCallDeclaration(outputs=reorder_out_geos)), name="moe_receive_reorder", capture=capture, configure=_finalize_reorder)
        expert_in, reorder_inv, reorder_op_id = reorder_outs[0], reorder_outs[1], f"{ctx.prefix}.moe_receive_reorder"
        if disp_quant and len(reorder_outs) > 2:
            a2a_scale = reorder_outs[2]

    return MoeDispatchArtifacts(
        decision, eplb, expert_in, dplan.group_rows, dplan.ep_routing, a2a_inv, None, a2a_pack,
        disp_op_id, (), None, EMPTY_SLOT, 0, partition, dispatch_quantized=disp_quant,
        dispatch_scale_dtype=a2a_sc_dt, dispatch_scale_shape=a2a_sc_sh, dispatch_scale_bytes=a2a_sc_b, dispatch_scale_group=a2a_sc_grp,
        dispatch_scale=a2a_scale, reorder_op_id=reorder_op_id, reorder_inv_map=reorder_inv,
        assignment_ledger=dplan.assignment_ledger, force_eplb_ledger=dplan.force_eplb_ledger,
        expert_tokens_op_id=expert_tokens_op_id,
    )


def emit_moe_dispatch(
    ctx: LayerBuildContext, emitter: SinglePassFfnEmitter, normed: TensorValue, routing_ids: TensorValue,
    routing_weights: TensorValue, *, dplan: MoeDispatchPlan, local_expert_inter: int, local_shared_inter: int,
    top_k: int, dispatch_dtype: DTypeCode, capture: Slot[PhysicalCaptureDeclaration], latent_width: int | None = None,
    routed_qplan: LinearQuantPlan | None = None, ag_setup: MoeAllgatherSetup | None = None,
    megamoe_members: tuple[LogicalOpNode, ...] = (), routed_quant_contract: Slot[OpQuantContract] = EMPTY_SLOT,
    num_shared_experts: int = 0,
) -> MoeDispatchArtifacts:
    """Emit MoE dispatch (or fused MegaMoE) finalized SSA nodes in single forward pass."""
    rctx, decision, eplb, partition = ctx.replica_ctx, dplan.decision, dplan.eplb, dplan.partition
    hidden = latent_width if latent_width is not None else rctx.model.hidden_size
    disp_op_id = f"{ctx.prefix}.unpack" if decision.mode == CommKind.MEGAMOE.value else f"{ctx.prefix}.dispatch"
    if decision.mode == CommKind.MEGAMOE.value:
        return _emit_megamoe_dispatch(ctx, emitter, normed, routing_ids, routing_weights, dplan=dplan, local_expert_inter=local_expert_inter, local_shared_inter=local_shared_inter, top_k=top_k, dispatch_dtype=dispatch_dtype, capture=capture, hidden=hidden, routed_qplan=routed_qplan, megamoe_members=megamoe_members, routed_quant_contract=routed_quant_contract, num_shared_experts=num_shared_experts)
    if decision.mode == CommKind.MC2_STAGED.value:
        return _emit_mc2_staged_dispatch(ctx, emitter, normed, routing_ids, dplan=dplan, top_k=top_k, capture=capture)
    if decision.mode == CommKind.ALLGATHER.value:
        return _emit_allgather_dispatch(ctx, emitter, normed, routing_ids, routing_weights, dplan=dplan, routed_qplan=routed_qplan, ag_setup=ag_setup, hidden=hidden, top_k=top_k, capture=capture)
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV, CommKind.EP_ALLTOALL}:
        return _emit_ep_collective_dispatch(ctx, emitter, normed, routing_ids, dplan=dplan, routed_qplan=routed_qplan, local_expert_inter=local_expert_inter, hidden=hidden, top_k=top_k, capture=capture, disp_op_id=disp_op_id)
    expert_in, inv_idx, pack_spec = _emit_local_permute(
        emitter, normed, routing_ids, tokens=dplan.tokens, hidden=hidden, routed_rows=dplan.routed_rows,
        eplb=eplb, top_k=top_k, act_dtype=rctx.act_dtype, use_v2=decision.use_v2_local_routing, name="dispatch", capture=capture,
        configure=lambda n: replace(n, execution=replace(n.execution, moe=replace(n.execution.moe, routing_realization=dplan.ep_routing, ffn_role=Slot.of("expert_dispatch")))),
    )
    return MoeDispatchArtifacts(decision, eplb, expert_in, dplan.group_rows, dplan.ep_routing, inv_idx, None, pack_spec, disp_op_id, (), None, EMPTY_SLOT, 0, partition, assignment_ledger=dplan.assignment_ledger, force_eplb_ledger=dplan.force_eplb_ledger)


def _finalize_unpack(spec: MoeRoutingKernelSpec) -> _ConfigureOp:
    def _fn(node: SsaOpSpec) -> SsaOpSpec:
        return replace(
            node,
            execution=replace(
                node.execution,
                fusion=replace(node.execution.fusion, semantic_effects=("moe_weighted_unpermute",)),
                kernels=Slot.of(KernelExecutionDeclarations(routing=Slot.of(spec))),
            ),
        )
    return _fn


def _emit_mc2_combine(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    expert_down: TensorValue,
    routing_weights: TensorValue,
    *,
    dispatch: MoeDispatchArtifacts,
    top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, MoeRoutingKernelSpec | None, str]:
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    out_rows = dispatch.partition.local_allocated_tokens
    comb_extra = (*dispatch.mc2_meta_ports, (PortName("weights"), routing_weights))
    assert dispatch.mc2_bundle is not None
    mc2_bundle = dispatch.mc2_bundle
    ep_owner = resolve_ep_owner(ep=ep, dp=rctx.scenario.parallel.dp, replica=rctx.replica)

    def _finalize_mc2_comb(node: SsaOpSpec) -> SsaOpSpec:
        patched_c = bind_mc2_staged_node_contracts(
            node, ep=ep, ep_rank=ep_owner, top_k=top_k, num_experts=dispatch.eplb.logical_experts,
            native_sym=dispatch.decision.mc2_combine_native, comm_stage="combine",
            bundle=mc2_bundle, act_dtype=rctx.act_dtype, partition=dispatch.partition,
        )
        width_c = patched_c.logical_outputs[0].shape[-1] if patched_c.logical_outputs and len(patched_c.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
        mat_c = replace(
            patched_c.execution.matrix.value_or(MatrixExecutionDeclaration()),
            matrix_input_capacity_shape=Slot.of((mc2_bundle.capacity_rows, width_c)),
            matrix_output_capacity_shape=Slot.of((dispatch.partition.local_allocated_tokens, width_c)),
        )
        return replace(patched_c, execution=replace(patched_c.execution, matrix=Slot.of(mat_c)))

    routed_out = emitter.moe_transport(
        expert_down, kind="mc2_protocol", axis="ep", world_size=ep, stage="combine",
        output_rows=Slot.of(out_rows), family=Slot.of(make_op_family("mc2_protocol")),
        dispatch_spec=EMPTY_SLOT, extra_inputs=comb_extra, name="unpack", capture=capture,
        configure=_finalize_mc2_comb,
    )[0]
    return routed_out, None, ""


def _emit_ep_collective_combine(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    expert_down: TensorValue,
    routing_weights: TensorValue,
    *,
    dispatch: MoeDispatchArtifacts,
    local_expert_inter: int,
    top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
    hidden: int,
) -> tuple[TensorValue, MoeRoutingKernelSpec | None, str]:
    rctx = ctx.replica_ctx
    ep = rctx.scenario.parallel.ep
    tokens = dispatch.partition.local_allocated_tokens
    decision = dispatch.decision
    kind_lit: Literal["alltoall", "alltoallv"] = "alltoallv" if decision.mode == CommKind.ALLTOALLV.value else "alltoall"
    var_lit: Literal["moe_alltoall", "moe_alltoallv", "moe_ep_alltoall_low_latency"] = (
        "moe_alltoallv" if decision.mode == CommKind.ALLTOALLV.value
        else ("moe_ep_alltoall_low_latency" if decision.mode == CommKind.EP_ALLTOALL.value else "moe_alltoall")
    )
    transport_by_mode: dict[MoeTransportMode, MoeTransportKind] = {
        "alltoall": "alltoall", "alltoallv": "alltoallv", "ep_alltoall": "ep_alltoall",
    }
    comb_rows = max(1, dispatch.partition.local_allocated_tokens * top_k) if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV} else tokens
    comb_spec = MoeDispatchKernelSpec(
        variant=var_lit, stage="combine", routing=dispatch.ep_routing,
        tokens=dispatch.partition.local_allocated_tokens, hidden_size=hidden,
        intermediate_size=local_expert_inter, dtype=rctx.act_dtype, top_k=top_k,
    )
    comb_in = expert_down
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV} and dispatch.reorder_inv_map is not None:
        unorder_call = NativeCallDeclaration(
            outputs=(TensorGeometry(PortName("output"), Slot.of(rctx.act_dtype), Slot.of(expert_down.layout.shape)),),
        )
        reorder_op_id = dispatch.reorder_op_id
        down_id = expert_down.producer

        def _finalize_unorder(node: SsaOpSpec) -> SsaOpSpec:
            u_rows = node.logical_outputs[0].shape[0] if node.logical_outputs else 1
            u_width = node.logical_outputs[0].shape[-1] if node.logical_outputs and len(node.logical_outputs[0].shape) >= 2 else rctx.model.hidden_size
            u_dt = node.logical_outputs[0].dtype if node.logical_outputs else rctx.act_dtype
            u_ops = OperandExecutionDeclaration(
                inverse_index_producer=Slot.of(NodeId(reorder_op_id)),
                inverse_index_dtype=Slot.of(DTypeCode.INT32),
                inverse_index_bytes=Slot.of(u_rows * _INT32_BYTES),
            )
            return replace(
                node,
                data_deps=(down_id, reorder_op_id),
                input_producers=(),
                quant=replace(node.quant, payload_dtype=Slot.of(u_dt), input_format=Slot.of(u_dt), output_format=Slot.of(u_dt)),
                sharding=OpShardingContract(local_experts=Slot.of(dispatch.eplb.local_physical_experts)),
                ports=replace(
                    node.ports,
                    payload_producer=Slot.of(NodeId(down_id)),
                    input_bindings=Slot.of((PortBindingRecord(NodeId(reorder_op_id), PortName("inverse_reorder_map")),)),
                ),
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT),
                    moe=replace(node.execution.moe, ffn_role=Slot.of("combine_unorder")),
                    operands=Slot.of(u_ops),
                    token_work=replace(node.execution.token_work, payload_rows=Slot.of(u_rows), row_elements=Slot.of(u_width)),
                ),
            )

        comb_in = emitter.native_vector(
            ((PortName("x"), expert_down), (PortName("inverse_reorder_map"), dispatch.reorder_inv_map)),
            family=make_op_family("routing"), output_dtype=Slot.of(rctx.act_dtype),
            native_call=Slot.of(unorder_call), name="moe_combine_unorder", capture=capture,
            configure=_finalize_unorder,
        )[0]

    combined = emitter.moe_transport(
        comb_in, kind=kind_lit, axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(comb_rows),
        family=Slot.of(make_op_family(kind_lit)), dispatch_spec=Slot.of(comb_spec), name="combine", capture=capture,
        configure=lambda n: bind_ep_collective_node_contracts(
            n, ep=ep, top_k=top_k, num_experts=dispatch.eplb.logical_experts,
            transport_kind=transport_by_mode[decision.mode], comm_stage="combine", ep_routing=dispatch.ep_routing,
        ),
    )[0]
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV} and dispatch.local_inverse_idx is not None:
        unp_rows = dispatch.partition.local_allocated_tokens
        unpack_spec = MoeRoutingKernelSpec(
            variant="moe_unpermute_finalize", tokens=unp_rows, hidden_size=hidden,
            num_experts=dispatch.eplb.logical_experts, top_k=top_k, dtype=rctx.act_dtype, output_dtype=rctx.act_dtype,
        )
        unperm_sym = (
            f"{cann_symbols.CANN_CALL_NAMESPACE}MoeFinalizeRouting"
            if decision.use_v2_local_routing else cann_symbols.MoeTokenUnpermute
        )
        unpack_call = NativeCallDeclaration(
            native_kinds=(unperm_sym,),
            outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((unp_rows, hidden))),),
        )
        unp = emitter.native_vector(
            ((PortName("x"), combined), (PortName("inverse_indices"), dispatch.local_inverse_idx), (PortName("weights"), routing_weights)),
            family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="unpack", capture=capture,
            configure=_finalize_unpack(unpack_spec),
        )[0]
        return unp, unpack_spec, f"{ctx.prefix}.unpack"
    return combined, None, ""


def emit_moe_combine(
    ctx: LayerBuildContext,
    emitter: SinglePassFfnEmitter,
    expert_down: TensorValue,
    routing_weights: TensorValue,
    *,
    dispatch: MoeDispatchArtifacts,
    local_expert_inter: int,
    top_k: int,
    capture: Slot[PhysicalCaptureDeclaration],
    latent_width: int | None = None,
) -> tuple[TensorValue, MoeRoutingKernelSpec | None, str]:
    """Emit MoE combine / unpermute finalized SSA nodes matching ``dispatch.decision``."""
    rctx = ctx.replica_ctx
    tokens = routing_weights.layout.shape[0]
    hidden = latent_width if latent_width is not None else rctx.model.hidden_size
    decision = dispatch.decision

    if decision.mode == CommKind.MC2_STAGED.value:
        return _emit_mc2_combine(
            ctx, emitter, expert_down, routing_weights, dispatch=dispatch,
            top_k=top_k, capture=capture,
        )
    if decision.mode in {CommKind.ALLTOALL, CommKind.ALLTOALLV, CommKind.EP_ALLTOALL}:
        return _emit_ep_collective_combine(
            ctx, emitter, expert_down, routing_weights, dispatch=dispatch,
            local_expert_inter=local_expert_inter, top_k=top_k, capture=capture,
            hidden=hidden,
        )

    assert dispatch.local_inverse_idx is not None
    out_rows = (rctx.active_tokens * dispatch.allgather_group) if decision.mode == CommKind.ALLGATHER.value else tokens
    w_in = dispatch.gathered_weights if (decision.mode == CommKind.ALLGATHER.value and dispatch.gathered_weights is not None) else routing_weights
    unpack_spec = MoeRoutingKernelSpec(
        variant="moe_unpermute_finalize", tokens=out_rows, hidden_size=hidden,
        num_experts=dispatch.eplb.logical_experts, top_k=top_k, dtype=rctx.act_dtype, output_dtype=rctx.act_dtype,
    )
    unperm_sym = (
        f"{cann_symbols.CANN_CALL_NAMESPACE}MoeFinalizeRouting"
        if decision.use_v2_local_routing else cann_symbols.MoeTokenUnpermute
    )
    unpack_call = NativeCallDeclaration(
        native_kinds=(unperm_sym,),
        outputs=(TensorGeometry(PortName("y"), Slot.of(rctx.act_dtype), Slot.of((out_rows, hidden))),),
    )
    unpermuted = emitter.native_vector(
        ((PortName("x"), expert_down), (PortName("inverse_indices"), dispatch.local_inverse_idx), (PortName("weights"), w_in)),
        family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="unpack", capture=capture,
        configure=_finalize_unpack(unpack_spec),
    )[0]
    if decision.mode == CommKind.ALLGATHER.value:
        routed_out = unpermuted
        if dispatch.allgather_group > 1:
            routed_out = emitter.collective(
                unpermuted, kind="reduce_scatter", axis=dispatch.allgather_axis,
                group_size=dispatch.allgather_group, dim=0,
                name=f"moe_{dispatch.allgather_axis}_reduce_scatter", capture=capture,
            )
        if rctx.scenario.parallel.tp > 1 and not dispatch.allgather_sp_active:
            routed_out = emitter.collective(
                routed_out, kind="allreduce", axis="tp", group_size=rctx.scenario.parallel.tp,
                name="moe_output_reduce", capture=capture,
            )
        return routed_out, unpack_spec, f"{ctx.prefix}.unpack"
    return unpermuted, unpack_spec, f"{ctx.prefix}.unpack"


@dataclass(frozen=True, slots=True)
class MoeLayerPlan:
    """Dispatch, projection and normalization choices shared by both expert paths."""

    dispatch: MoeDispatchPlan
    spmd: SpmdPlan
    routed: LinearQuantPlan
    shared_up: LinearQuantPlan
    shared_down: LinearQuantPlan
    latent_quant: LinearQuantPlan
    latent: int
    local_expert_inter: int
    local_shared_inter: int
    top_k: int
    num_experts: int
    router_cast: Slot[DTypeCode]
    router_output: DTypeCode
    has_latent: bool
    separate_shared: bool
    raw_eager: bool
    use_mso: bool
    use_shared_sp: bool
    align_entry: bool
    parallel_norms: bool
    moe_only_sp: bool
    pre_router_sp: bool
    direct_norm_payload: bool

    @property
    def post_router_sp(self) -> bool:
        return self.moe_only_sp and not self.pre_router_sp


def plan_moe_layer(
    ctx: LayerBuildContext, pre_sp_tokens: int, *, standard: bool, superkernel: bool,
) -> MoeLayerPlan:
    """Resolve local row ownership and all expert paths before emitting SSA."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    par, mc = rctx.scenario.parallel, rctx.scenario.moe_comm
    moe_policy = rctx.scenario.stack_policy_bundle.moe
    tp, ep = par.tp, par.ep
    hidden = rctx.model.hidden_size
    latent = plan.expert_latent_size if plan.expert_latent_size > 0 else hidden
    has_latent = latent != hidden
    num_experts = plan.num_experts or rctx.model.num_experts
    top_k = plan.top_k or rctx.model.top_k or 1
    expert_inter = plan.moe_intermediate_size or rctx.model.moe_intermediate_size or plan.intermediate_size
    local_expert_inter = max(1, expert_inter // par.etp)
    has_shared = plan.num_shared_experts > 0 or plan.shared_intermediate_size > 0
    shared_inter = plan.shared_intermediate_size or (plan.num_shared_experts * expert_inter)
    local_shared_inter = max(1, shared_inter // (1 if par.shared_expert_dp else tp))

    eplb = resolve_eplb_slot_geometry(plan, par, rctx.replica, force_eplb_mode=mc.force_eplb_mode)
    routed_qplan = resolve_ffn_quant_plan(rctx, plan, "routed_expert")
    validate_routed_expert_partition(
        rctx.scenario.stack_policy_bundle, weight_dtype=routed_qplan.weight_dtype,
        activation_dtype=routed_qplan.quant_act_dtype, weight_block=routed_qplan.weight_block,
        intermediate_size_per_partition=local_expert_inter,
    )
    shared_up_qplan = resolve_ffn_quant_plan(rctx, plan, "shared_expert.gate_up")
    shared_down_qplan = resolve_ffn_quant_plan(rctx, plan, "shared_expert.down")
    latent_qplan = resolve_ffn_quant_plan(rctx, plan, "latent_moe") if has_latent else routed_qplan
    decision = resolve_moe_transport_decision(
        ctx, eplb, routed_weight_tag=routed_qplan.tag,
        routed_is_mx=routed_qplan.is_mx, has_shared=has_shared,
        shared_qplan=(shared_up_qplan if has_shared and shared_up_qplan == shared_down_qplan else None),
        has_latent=has_latent, shared_inter_matches=(local_shared_inter == local_expert_inter),
    )
    emit_separate_shared = has_shared and not decision.fuse_shared_expert
    is_raw_eager = is_raw_eager_runtime(rctx) or not moe_policy.supports_optional_fusions
    use_mso = mc.multistream_shared_expert and emit_separate_shared and rctx.role != ExecutionRole.DRAFT.value

    spmd_plan = plan_spmd_sharding(rctx.step)
    router_cast, router_output = resolve_router_dtypes(plan, rctx.model, rctx.act_dtype)
    use_shared_sp = (
        emit_separate_shared and ep > 1 and tp > 1 and not par.shared_expert_dp
        and spmd_plan.sp_enabled and spmd_plan.uses_flashcomm1_sp and not is_raw_eager
    )
    align_entry = (
        superkernel and standard
        and spmd_plan.uses_flashcomm1_sp
        and rctx.scenario.stack_policy_bundle.sp_norm.aligns_superkernel_moe_entry
    )
    parallel_norms = (
        standard and plan.has_sandwich_norm and plan.ffn == LayerFfn.MOE
        and plan.num_shared_experts > 0 and not (plan.hyper_connections and plan.hc_lowrank > 0)
    )
    input_sharded = spmd_plan.uses_flashcomm1_sp
    dplan = resolve_moe_dispatch_plan(
        ctx, pre_sp_tokens, decision=decision, eplb=eplb, top_k=top_k,
        input_sharded=input_sharded and decision.mode not in {CommKind.ALLGATHER, CommKind.LOCAL},
        routed_qplan=routed_qplan, latent_width=latent,
    )
    # The EP partition owns the token mask. A full-layer SP stream already carries its TP shard.
    moe_only_sp = (
        decision.mode not in {CommKind.ALLGATHER, CommKind.LOCAL} and dplan.partition.uses_right_to_tp
        and not input_sharded
    )
    pre_router_sp = (
        moe_only_sp and spmd_plan.flashcomm1_enabled and not is_raw_eager
        and not emit_separate_shared and router_cast is None
    )
    direct_norm_payload = (
        decision.mode == CommKind.MC2_STAGED.value
        and moe_policy.mc2_staged_uses_v3
        and not moe_only_sp
        and dplan.partition.local_allocated_tokens == pre_sp_tokens
        and not has_latent
    )

    return MoeLayerPlan(
        dispatch=dplan, spmd=spmd_plan, routed=routed_qplan, shared_up=shared_up_qplan,
        shared_down=shared_down_qplan, latent_quant=latent_qplan, latent=latent,
        local_expert_inter=local_expert_inter, local_shared_inter=local_shared_inter,
        top_k=top_k, num_experts=num_experts,
        router_cast=Slot.of(router_cast) if router_cast is not None else EMPTY_SLOT,
        router_output=router_output, has_latent=has_latent, separate_shared=emit_separate_shared,
        raw_eager=is_raw_eager, use_mso=use_mso, use_shared_sp=use_shared_sp,
        align_entry=align_entry, parallel_norms=parallel_norms, moe_only_sp=moe_only_sp,
        pre_router_sp=pre_router_sp, direct_norm_payload=direct_norm_payload,
    )


__all__ = (
    "MoeLayerPlan", "plan_moe_layer",
    "ContractLinearMethod", "EplbSlotGeometry", "FfnQuantCategory", "FfnQuantizedEpilogue", "LinearQuantPlan",
    "MoeAllgatherSetup", "MoeDispatchArtifacts", "MoeDispatchPlan",
    "MoeTransportDecision", "MoeTransportMode", "ScaleFormat", "SinglePassFfnEmitter",
    "balanced_expert_rows", "build_ep_routing_realization", "build_matrix_quant_contract",
    "emit_moe_allgather_setup", "emit_moe_combine", "emit_moe_dispatch",
    "expert_group_encoding", "ffn_quant_params", "ffn_quantized_epilogue",
    "is_raw_eager_runtime", "megamoe_quant_contract",
    "plan_from_token", "resolve_eplb_slot_geometry",
    "resolve_linear_quant_plan", "resolve_moe_dispatch_plan", "resolve_moe_transport_decision",
    "resolve_router_dtypes", "scale_slot", "uses_moe_muls_add", "with_capacity_outputs",
)
