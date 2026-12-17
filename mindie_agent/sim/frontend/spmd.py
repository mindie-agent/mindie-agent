# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified clean-sheet L5 SPMD sharding and collective planning micro-capsule.

[Role] Plan and emit pure SSA ``LogicalOpNode`` communication obligations across
  all seven parallelism dimensions (TP, SP, DP, EP, PP, PCP, DCP) plus
  FlashComm1 and fine-grained ``scoped_tp``:
  * ``plan_spmd_sharding(step) -> SpmdPlan`` derives immutable communicator
    groups, scoped TP domains, SP ``ExplicitPaddingPlan``, DP->EP transition
    policy, PP stage-boundary/micro-batch pairing, and PCP/DCP geometry;
  * ``emit_spmd_pre_attn`` / ``emit_spmd_post_attn`` / ``emit_spmd_post_ffn`` /
    ``emit_pp_boundary`` provide the canonical hooks called by ``driver.py``.
[Invariants] Strictly L5 (never imports L6 ``explain/`` or L7 ``agent/``);
  zero model-name branching (AG014); uses Wave 0 SSA ``ExplicitPaddingPlan``
  for non-divisible SP/ReduceScatter partitioning and NEVER hand-emits A3
  ``MemSet`` + ``PadV3`` companion expansions (AG023..AG027); never writes
  prose into ``LogicalOpNode.provenance``; never self-certifies obligations.
[Timeouts & Locks] Pure in-memory SSA planning and graph emission; no I/O.
[Side-Effect Policy] Appends detached explain nodes only to caller-supplied
  ``ExplainAccumulator``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil, prod
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CommunicatorId, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.comm_group_algebra import (
    RankLatticeSpec,
    validate_fine_grained_tp_groups,
)
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.feature_plan import ForceEplbMode
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import AttnResParams, HyperConnKernelSpec
from mindie_agent.sim.ir.logical_graph import ExplicitPaddingPlan, LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
    RankShardSize,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeProgramExecution,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, VectorTermBinding
from mindie_agent.sim.ir.tensor_geometry import derive_divisible_padding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.infer import build_affine_realization
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaNodeContractSpec,
    SsaOpSpec,
)
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerAttention, LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.types import HcclExpansionMode

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    NormalizationFacts,
    ReplicaBuildContext,
    build_capture_declaration,
    tensor_bytes,
)
from .modes import (
    AdmissionTier,
    BoundaryDirection,
    CommKind,
    CommStage,
    ExecutionRole,
    ExecutionTrack,
    IndexInput,
    MlaPlane,
    ParallelAxis,
    SpeculationMode,
    StackKind,
    StageRole,
    StepKind,
)
from .quantization import QuantPreset
from .spmd_cp import (
    CP_DECODE_COMM_STREAM,
    CP_WEIGHT_STREAM,
    CollectiveOpKind,
    ContextParallelPlan,
    DcpIndexerMergeKind,
    DcpOutputExchangeKind,
    DcpQueryExchangeMode,
    IrHcclExpansionMode,
    collective_contract_spec,
    collective_execution_components,
    emit_cp_pre_attn,
    emit_dcp_output_exchange_and_lse_merge,
    emit_dcp_query_exchange,
    emit_dcp_sharded_indexer_comm,
    emit_pcp_hidden_gather_restore,
    emit_pcp_kv_allgather,
    emit_pcp_o_proj_weight_allgather,
    is_fast_sfa_dcp_exchange,
    map_hccl_expansion_mode,
    pcp_uniform_peer_rows,
    plan_context_parallel,
    sharded_candidate_allgather_tiles,
    sharded_fused_sort_eligible,
    sharded_indexer_tile_rows,
)

SpmdContext: TypeAlias = ReplicaBuildContext | LayerBuildContext


class TpCommMode(StrEnum):
    NONE = "none"
    ALLREDUCE = "allreduce"
    FLASHCOMM1_SP = "flashcomm1_sp"


EpTransportKind: TypeAlias = Literal["none", "allgather", "alltoall", "mc2"]
PpStageRole: TypeAlias = Literal["send", "recv", "send_recv", "first", "middle", "last", "single"]
ScopedBoundaryDirection: TypeAlias = Literal["enter", "exit"]

_SCOPE_ALIASES: dict[str, str] = {
    "attn": "attention", "attention": "attention",
    "mlp": "mlp", "dense_mlp": "mlp", "ffn": "mlp",
    "lm_head": "lm_head", "lmhead": "lm_head", "lmhead_tp": "lm_head",
    "lmhead_tp_size": "lm_head", "lmhead_tensor_parallel_size": "lm_head", "logits": "lm_head",
    "shared_expert": "shared_expert", "embedding": "embedding",
    "embedding_tp": "embedding", "embed_tp": "embedding",
    "embedding_tensor_parallel_size": "embedding",
}


def _canonical_scope(scope: str) -> str:
    key = scope.strip().lower()
    if key in _SCOPE_ALIASES:
        return _SCOPE_ALIASES[key]
    return key


@dataclass(frozen=True, slots=True)
class ScopedTpDomainPlan:
    """Fine-grained local TP domain plan for one sub-module scope."""

    scope: str
    width: int
    stride: int
    spans_dp: bool
    axis: Literal["tp", "local_tp"]
    entry_collective: Literal["none", "allgather"]
    exit_collective: Literal["none", "reduce_scatter", "allreduce"]
    groups: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class DpEpTransitionPlan:
    """Attention-DP to MoE-EP domain transition policy and communicator groups."""

    dp: int
    ep: int
    etp: int
    ep_transport: EpTransportKind
    effective_fused_mc2: int
    hccl_op_expansion_mode: HcclExpansionMode
    shared_expert_dp: bool
    force_eplb_mode: ForceEplbMode
    needs_dp_to_ep_gather: bool
    needs_ep_dispatch_combine: bool
    ep_groups: tuple[tuple[int, ...], ...]
    dp_groups: tuple[tuple[int, ...], ...]
    tp_groups: tuple[tuple[int, ...], ...]
    expert_tp_groups: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class PpStageBoundaryPair:
    """Adjacent PP stage boundary linking stage ``src_stage`` exit to ``dst_stage`` entry."""

    src_stage: int
    dst_stage: int
    send_layer_idx: int
    recv_layer_idx: int
    peer_groups: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class PpMicroBatchSlot:
    """Paired micro-batch Send/Recv slot across one PP stage boundary."""

    micro_batch_idx: int
    src_stage: int
    dst_stage: int
    pair_id: str
    send_op_name: str
    recv_op_name: str


@dataclass(frozen=True, slots=True)
class PpBoundaryPlan:
    """Pipeline Parallel stage partitioning, peer groups, and micro-batch pairing."""

    pp: int
    pp_layer_partition: tuple[int, ...]
    stage_layer_ranges: tuple[tuple[int, int], ...]
    boundary_pairs: tuple[PpStageBoundaryPair, ...]
    micro_batches: int
    micro_batch_schedule: tuple[PpMicroBatchSlot, ...]
    pp_groups: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class SpmdPlan:
    """Complete immutable 7-axis SPMD sharding and collective obligation plan."""

    world_size: int
    tp: int
    dp: int
    ep: int
    pp: int
    pcp: int
    dcp: int
    etp: int
    sp_enabled: bool
    flashcomm1_enabled: bool
    tp_comm_mode: TpCommMode
    scoped_tp: tuple[ScopedTpDomainPlan, ...]
    sp_padding: Slot[ExplicitPaddingPlan]
    dp_ep: DpEpTransitionPlan
    pp_schedule: PpBoundaryPlan
    cp_plan: ContextParallelPlan
    hccl_op_expansion_mode: HcclExpansionMode
    lattice: RankLatticeSpec
    deferred_sp_layer: int = 0

    @property
    def uses_flashcomm1_sp(self) -> bool:
        return self.tp > 1 and self.tp_comm_mode == TpCommMode.FLASHCOMM1_SP

    def scoped_domain(self, scope: str) -> Slot[ScopedTpDomainPlan]:
        canon = _canonical_scope(scope)
        for entry in self.scoped_tp:
            if entry.scope == canon:
                return Slot.of(entry)
        return EMPTY_SLOT

    def tp_width_for_scope(self, scope: str) -> int:
        dom = self.scoped_domain(scope)
        return dom.value.width if dom.present else self.tp

    def stage_for_layer(self, layer_idx: int) -> int:
        for stage, (start, end) in enumerate(self.pp_schedule.stage_layer_ranges):
            if start <= layer_idx < end:
                return stage
        return max(0, len(self.pp_schedule.stage_layer_ranges) - 1)

    def is_stage_first_layer(self, layer_idx: int) -> bool:
        return any(layer_idx == start and stage > 0 for stage, (start, _) in enumerate(self.pp_schedule.stage_layer_ranges))

    def is_stage_last_layer(self, layer_idx: int) -> bool:
        last_stage = len(self.pp_schedule.stage_layer_ranges) - 1
        return any(layer_idx == end - 1 and stage < last_stage for stage, (_, end) in enumerate(self.pp_schedule.stage_layer_ranges))


def _build_scoped_tp_plans(
    lattice: RankLatticeSpec,
    scoped_pairs: tuple[tuple[str, int], ...],
    linear_pairs: tuple[tuple[str, int], ...],
) -> tuple[ScopedTpDomainPlan, ...]:
    merged = {_canonical_scope(name): width for name, width in (*linear_pairs, *scoped_pairs)}
    plans: list[ScopedTpDomainPlan] = []
    for scope, width in sorted(merged.items()):
        if width <= 1:
            plans.append(ScopedTpDomainPlan(
                scope, 1, 1, False, "tp", "none", "none", tuple((r,) for r in range(lattice.world_size)),
            ))
            continue
        spans_dp = width > lattice.tp and lattice.dp > 1
        stride = lattice.tp if (spans_dp and lattice.tp > 1 and width % lattice.tp == 0) else 1
        eff_width = width // stride if stride > 1 else width
        groups = (
            validate_fine_grained_tp_groups(lattice, width)
            if lattice.external_dp * lattice.pcp == 1 and (lattice.dp * lattice.tp) % width == 0
            else tuple(tuple(range(s, s + width)) for s in range(0, lattice.world_size, width))
        )
        axis: Literal["tp", "local_tp"] = "local_tp" if (spans_dp or width != lattice.tp) else "tp"
        plans.append(ScopedTpDomainPlan(
            scope, eff_width if stride > 1 else width, stride, spans_dp, axis,
            "allgather" if spans_dp else "none",
            "reduce_scatter" if spans_dp else "allreduce", groups,
        ))
    return tuple(plans)


def _build_pp_boundary_plan(
    lattice: RankLatticeSpec, partition: tuple[int, ...], micro_batches: int,
) -> PpBoundaryPlan:
    if micro_batches < 1:
        raise ModelingError(f"spmd_pp_invalid_micro_batches:{micro_batches}")
    ranges: list[tuple[int, int]] = []
    offset = 0
    for count in partition:
        ranges.append((offset, offset + count))
        offset += count
    pp_groups = lattice.pp_groups()
    boundaries: list[PpStageBoundaryPair] = []
    mb_slots: list[PpMicroBatchSlot] = []
    for stage in range(lattice.pp - 1):
        _, end = ranges[stage]
        peer_pairs = tuple((grp[stage], grp[stage + 1]) for grp in pp_groups if len(grp) > stage + 1)
        boundaries.append(PpStageBoundaryPair(stage, stage + 1, end - 1, end, peer_pairs))
        for mb in range(micro_batches):
            pair_id = f"pp:mb{mb}:s{stage}->s{stage + 1}"
            mb_slots.append(PpMicroBatchSlot(
                mb, stage, stage + 1, pair_id,
                f"pp_send_mb{mb}_s{stage}_to_s{stage + 1}", f"pp_recv_mb{mb}_s{stage}_to_s{stage + 1}",
            ))
    return PpBoundaryPlan(
        lattice.pp, partition, tuple(ranges), tuple(boundaries),
        micro_batches, tuple(mb_slots), pp_groups,
    )


def _normalization_facts(step: ResolvedStep) -> tuple[bool, bool]:
    """Return ``(has_unit_offset_norm, standalone_gemma_rmsnorm)`` from model facts."""
    plan_unit_offset = any(bool(p.norm_unit_offset) for p in step.scenario.model_spec.layer_plans)
    norm = NormalizationFacts.from_model(step.scenario.model_spec)
    return plan_unit_offset or bool(norm.weight_offset), norm.standalone_gemma


def _is_moe_only_sp_model(step: ResolvedStep, *, has_unit_offset: bool) -> bool:
    """True for pure standard-GQA MoE models whose SP is scoped to MoE only."""
    plans = step.scenario.model_spec.layer_plans
    return (
        step.scenario.model_traits.is_moe
        and {p.attention for p in plans} == {LayerAttention.GQA}
        and not has_unit_offset
        and not any(p.q_output_gate or p.indexer for p in plans)
    )


def _resolve_sp_and_tp_mode(step: ResolvedStep) -> tuple[bool, bool, TpCommMode]:
    """Resolve ``(sp_enabled, flashcomm1_enabled, tp_comm_mode)`` aligned with W_REF."""
    scen = step.scenario
    par, mc, traits, spec = scen.parallel, scen.moe_comm, scen.model_traits, scen.spec
    if par.tp <= 1:
        return False, False, TpCommMode.NONE
    plans = scen.model_spec.layer_plans
    has_unit_offset, standalone_gemma = _normalization_facts(step)
    raw_sp, raw_fc1 = spec.parallel.sp, spec.opt.flashcomm1
    sp_set, fc1_set = is_set(raw_sp), is_set(raw_fc1)
    allows_opt = scen.stack_profile.allows_optional_fusions
    is_eager_track = is_set(spec.opt.feature_track) and str(spec.opt.feature_track).strip().lower() == ExecutionTrack.EAGER
    stack_opt = allows_opt and scen.stack_profile.stack_id != StackKind.IDEAL_TARGET and not is_eager_track

    if traits.is_moe:
        kda_hc = any(p.attention == LayerAttention.KDA and (p.hc_mult > 1 or p.hyper_connections) for p in plans)
        mesh_ok = par.ep >= par.tp and par.ep % par.tp == 0 and (par.pp == 1 or not kda_hc)
        if not mesh_ok:
            return False, False, TpCommMode.ALLREDUCE
        arch_sp = not allows_opt and par.pcp > 1 and any(p.attention == LayerAttention.KDA for p in plans)
        fc1_override = fc1_set and bool(raw_fc1) and allows_opt and par.ep > 1 and par.pp > 1
        if fc1_override:
            requested = True
        elif sp_set:
            requested = bool(raw_sp)
        elif fc1_set:
            requested = bool(raw_fc1) and allows_opt
        elif mc.flashcomm1_enabled and stack_opt:
            requested = True
        else:
            requested = stack_opt or arch_sp
        if stack_opt and par.ep > 1 and par.pp == 1:
            kda_ar = any(p.residual_block_size > 0 and p.attention == LayerAttention.KDA for p in plans)
            if standalone_gemma or (kda_ar and (not sp_set or not traits.has_dsa_indexer)):
                requested = True
        if not requested:
            # Without full-layer FlashComm1 SP (sp=False, flashcomm1=False), vllm-ascend
            # MoE with ep >= tp > 1 still shards tokens across TP for EP dispatch and
            # AllGathers back after combine (moe_only_sp), keeping attention on TP AR.
            moe_tp_sp = stack_opt and par.ep >= par.tp
            return False, moe_tp_sp, TpCommMode.ALLREDUCE
        if _is_moe_only_sp_model(step, has_unit_offset=has_unit_offset):
            return False, mc.flashcomm1_enabled or requested, TpCommMode.ALLREDUCE
        return True, mc.flashcomm1_enabled or requested, TpCommMode.FLASHCOMM1_SP

    # Dense models (ep == 1): only GDN-hybrid dense (pp == 1) activates FlashComm1 SP.
    if par.ep == 1 and par.pp == 1 and traits.has_gdn:
        if fc1_set and bool(raw_fc1) and allows_opt:
            active = True
        elif sp_set:
            active = bool(raw_sp)
        elif fc1_set:
            active = False
        elif mc.flashcomm1_enabled and stack_opt:
            active = True
        else:
            active = stack_opt and step.phase == StepKind.PREFILL.value
        if active:
            return True, mc.flashcomm1_enabled or active, TpCommMode.FLASHCOMM1_SP
        return False, False, TpCommMode.ALLREDUCE

    # Non-GDN dense models stay on TP AllReduce in driver; retain sp_enabled only for
    # explicit counterfactual ParallelSpec(sp=True) boundary probes without flashcomm1.
    cf_sp = sp_set and bool(raw_sp) and not fc1_set and scen.admission_tier == AdmissionTier.COUNTERFACTUAL_HYPOTHESIS.value
    return cf_sp, False, TpCommMode.ALLREDUCE


def _compute_deferred_sp_layer(step: ResolvedStep, *, sp_enabled: bool, tp: int) -> int:
    """Defer SP entry until ``first_moe`` for dense-prefix MoE models (``W_REF/body.py:908``)."""
    if not sp_enabled or tp <= 1 or step.active_tokens <= 0:
        return 0
    scen = step.scenario
    if scen.parallel.pp != 1 or scen.capture.npugraph_ex or (
        is_set(scen.spec.opt.enable_super_kernel) and scen.spec.opt.enable_super_kernel
    ):
        return 0
    plans = scen.model_spec.layer_plans
    first_moe = next((i for i, lp in enumerate(plans) if lp.uses_moe), 0)
    if first_moe <= 0:
        return 0
    _, standalone_gemma = _normalization_facts(step)
    if not (all(lp.uses_mla for lp in plans) or standalone_gemma):
        return 0
    if not all(not lp.uses_moe for lp in plans[:first_moe]):
        return 0
    if any(lp.hyper_connections or lp.hc_mult > 1 or lp.hc_lowrank > 0 or lp.residual_block_size > 0 for lp in plans):
        return 0
    return first_moe


def plan_spmd_sharding(step: ResolvedStep, *, micro_batches: int = 1) -> SpmdPlan:
    """Derive the unified 7-axis ``SpmdPlan`` from a ``ResolvedStep``."""
    scen = step.scenario
    par, mc, traits = scen.parallel, scen.moe_comm, scen.model_traits
    lattice = RankLatticeSpec(par.tp, par.dp, par.pp, par.pcp, par.dcp, par.ep, par.etp)
    sp_enabled, flashcomm1_enabled, tp_mode = _resolve_sp_and_tp_mode(step)
    deferred_sp = _compute_deferred_sp_layer(step, sp_enabled=sp_enabled, tp=par.tp)
    sp_padding: Slot[ExplicitPaddingPlan] = (
        Slot.of(derive_divisible_padding(step.active_tokens, par.tp, axis=0))
        if sp_enabled and par.tp > 1 and step.active_tokens > 0 else EMPTY_SLOT
    )
    if traits.is_moe and par.ep > 1:
        ep_transport: EpTransportKind = (
            "mc2" if (mc.effective_fused_mc2 > 0 or mc.moe_comm_mode == CommKind.MC2.value)
            else ("allgather" if mc.moe_comm_mode == CommKind.ALLGATHER.value else "alltoall")
        )
    elif traits.is_moe and par.dp > 1 and mc.moe_comm_mode == CommKind.ALLGATHER.value:
        ep_transport = "allgather"
    else:
        ep_transport = "none"

    dp_ep = DpEpTransitionPlan(
        par.dp, par.ep, par.etp, ep_transport, mc.effective_fused_mc2, mc.hccl_op_expansion_mode,
        par.shared_expert_dp, mc.force_eplb_mode, ep_transport == CommKind.ALLGATHER.value,
        ep_transport in {CommKind.ALLTOALL, CommKind.MC2}, lattice.ep_groups(), lattice.dp_groups(),
        lattice.tp_groups(), lattice.expert_tp_groups(),
    )
    eff_mb = min(par.pp, step.batch_size) if (micro_batches == 1 and par.pp > 1 and step.batch_size > 1) else micro_batches
    return SpmdPlan(
        par.world_size, par.tp, par.dp, par.ep, par.pp, par.pcp, par.dcp, par.etp,
        sp_enabled, flashcomm1_enabled, tp_mode,
        _build_scoped_tp_plans(lattice, par.scoped_tp, par.linear_sharding),
        sp_padding, dp_ep, _build_pp_boundary_plan(lattice, par.pp_layer_partition, eff_mb),
        plan_context_parallel(step, lattice), mc.hccl_op_expansion_mode, lattice,
        deferred_sp_layer=deferred_sp,
    )


def _unpack_context(
    ctx: SpmdContext, layer_idx: int, plan: SpmdPlan | None,
) -> tuple[ReplicaBuildContext, LayerPlan | None, int, SpmdPlan]:
    ctx_stage = ctx.stage
    if isinstance(ctx, LayerBuildContext):
        rctx = ctx.replica_ctx
        return rctx, ctx.plan, ctx_stage, plan if plan is not None else plan_spmd_sharding(rctx.step)
    spmd_plan = plan if plan is not None else plan_spmd_sharding(ctx.step)
    layer_plan = ctx.model.layer_plans[layer_idx] if 0 <= layer_idx < len(ctx.model.layer_plans) else None
    return ctx, layer_plan, spmd_plan.stage_for_layer(layer_idx) if layer_idx >= 0 else ctx_stage, spmd_plan


def _make_builder(rctx: ReplicaBuildContext, *, prefix: str, layer_idx: int, stage: int) -> LogicalGraphBuilder:
    return LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=rctx.role, stage=stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )


def _group_containing(groups: tuple[tuple[int, ...], ...], rank: int) -> tuple[int, ...]:
    for group in groups:
        if rank in group:
            return group
    return groups[0] if groups else ()


def _record_explain(
    explain: ExplainAccumulator | None, policy_id: str, op_id: str, label: str,
    relation: str, payload: tuple[tuple[str, str], ...] = (),
) -> None:
    if explain is not None:
        explain.add_node(f"op:{op_id}", "logical_op", label, payload)
        explain.link(policy_id, f"op:{op_id}", relation)


def _emit_sp_collective(
    rctx: ReplicaBuildContext, x: TensorValue, *, kind: Literal["allgather", "reduce_scatter"],
    valid_tokens: int, tp: int, layer_idx: int, stage: int, prefix: str, name: str,
    expansion_mode: HcclExpansionMode, group_ranks: tuple[int, ...],
    capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
    unpad_view: bool = False,
    view_name: str = "",
    source_tag: str = "",
    preserve_narrow_alias: bool = False,
    emit_input_affine_realization: bool = False,
    structure_block: Slot[op_enums.StructureBlock] = EMPTY_SLOT,
    finalize_output: Slot[Callable[[SsaOpSpec], SsaOpSpec]] = EMPTY_SLOT,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit SP/FlashComm1 AllGather or ReduceScatter with Wave 0 ``ExplicitPaddingPlan``."""
    builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
    tp_axis = Slot.of(AxisName("tp"))
    if kind == CommKind.ALLGATHER.value:
        pad_plan = derive_divisible_padding(valid_tokens, tp, axis=0)
        local_rows, padded_rows = x.layout.shape[0], x.layout.shape[0] * tp
        if padded_rows != pad_plan.padded_extent:
            eff_valid = min(valid_tokens, padded_rows)
            pad_plan = ExplicitPaddingPlan(
                0, eff_valid, padded_rows, max(0, padded_rows - eff_valid),
                alignment=tp, local_padded_extent=Slot.of(local_rows),
            )
        coll_val = builder.collective(
            x, kind="allgather", axis="tp", group_size=tp, dim=0,
            ordered_group_ranks=group_ranks, padding_plan=Slot.of(pad_plan), name=name, capture=capture,
        )
        sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp), gathered=Slot.of(True))
        phys_in, phys_out = (local_rows, *x.layout.shape[1:]), (padded_rows, *x.layout.shape[1:])
        out_val = (
            builder.narrow(coll_val, axis=0, start=0, length=pad_plan.valid_extent)
            if pad_plan.has_padding and preserve_narrow_alias
            else (
                TensorValue(
                    coll_val.producer, coll_val.dtype,
                    TensorLayout.contiguous((pad_plan.valid_extent, *coll_val.layout.shape[1:])),
                    coll_val.output, layout_kind="ND",
                )
                if pad_plan.has_padding else coll_val
            )
        )
    else:
        pad_plan = derive_divisible_padding(x.layout.shape[0], tp, axis=0)
        coll_val = builder.collective(
            x, kind="reduce_scatter", axis="tp", group_size=tp, dim=0, ordered_group_ranks=group_ranks,
            pad_policy="explicit_pad", padding_plan=Slot.of(pad_plan), name=name, capture=capture,
        )
        out_val = coll_val
        sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp), reduce_scattered=Slot.of(True))
        phys_in = (pad_plan.padded_extent, *x.layout.shape[1:])
        phys_out = (pad_plan.local_padded_extent.value, *x.layout.shape[1:])
    sharding = OpShardingContract(
        group_axis=tp_axis, comm_axis=tp_axis, collective=Slot.of(kind),
        comm_group_size=Slot.of(tp), tp=Slot.of(tp), sp=Slot.of(True),
        group_ranks=group_ranks, sequence_parallel=Slot.of(sp_decl),
    )
    builder.configure_node(
        coll_val,
        collective_contract_spec(
            sharding=sharding, expansion_mode=expansion_mode, collective_op=kind,
            ordered_ranks=group_ranks, source_tag=source_tag or f"spmd.flashcomm1_{kind}",
            physical_in_shape=Slot.of(phys_in), physical_out_shape=Slot.of(phys_out),
        ),
    )
    if structure_block.present:
        builder.configure_node(
            coll_val,
            SsaNodeContractSpec(lowering=Slot.of(OpLoweringContract(structure_block=structure_block))),
        )
    if kind == CommKind.ALLGATHER.value and emit_input_affine_realization and x.layout.elements > 0:
        in_real = build_affine_realization(x, PortName("x"))
        builder.configure_node(coll_val, SsaNodeContractSpec(ports=Slot.of(OpPortContract(affine_realizations=(in_real,)))))
    trim = kind == CommKind.ALLGATHER.value and unpad_view and pad_plan.has_padding
    # Publish the valid result only. A padded gather feeds the trimming view.
    configure = finalize_output.value if finalize_output.present else None
    (node,) = builder.emit_logical_nodes(
        stage=stage, requests=rctx.request_ids, layer_idx=layer_idx, configure=None if trim else configure,
    )
    _record_explain(
        explain, "policy:parallel", node.op_id,
        f"L{layer_idx} SP/FlashComm1 {kind} (tp={tp}, pad_after={pad_plan.pad_after})",
        f"emits_sp_{kind}", (("tp", str(tp)), ("valid_tokens", str(pad_plan.valid_extent))),
    )
    if trim:
        vb = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        ag_tv = TensorValue(
            producer=node.op_id, dtype=x.dtype,
            layout=TensorLayout.contiguous(phys_out), output=str(out_val.output), layout_kind="ND",
        )
        viewed = vb.materialize_view(
            vb.narrow(ag_tv, axis=0, start=0, length=pad_plan.valid_extent),
            name=view_name or f"{name}_view",
        )
        if structure_block.present:
            vb.configure_node(
                viewed,
                SsaNodeContractSpec(lowering=Slot.of(OpLoweringContract(structure_block=structure_block))),
            )
        if rctx.role == ExecutionRole.DRAFT.value and capture.present:
            vb.configure_node(viewed, SsaNodeContractSpec(capture=capture))
        view_nodes = vb.emit_logical_nodes(
            stage=stage, requests=rctx.request_ids, layer_idx=layer_idx, configure=configure,
        )
        return (node, *view_nodes), viewed
    return (node,), out_val


def _emit_tp_allreduce(
    rctx: ReplicaBuildContext, x: TensorValue, *, axis: MeshAxisName, group_axis_name: str,
    group_size: int, layer_idx: int, stage: int, prefix: str, name: str,
    expansion_mode: HcclExpansionMode, group_ranks: tuple[int, ...],
    local_tp_width: Slot[int] = EMPTY_SLOT, local_tp_stride: Slot[int] = EMPTY_SLOT,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
    out = builder.collective(
        x, kind="allreduce", axis=axis, group_size=group_size,
        ordered_group_ranks=group_ranks, name=name, capture=capture,
    )
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(group_axis_name)), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of("allreduce"), comm_group_size=Slot.of(group_size), tp=Slot.of(group_size),
        group_ranks=group_ranks, local_tp_width=local_tp_width, local_tp_stride=local_tp_stride,
        local_tp_applied=Slot.of(True) if group_axis_name == ParallelAxis.LOCAL_TP.value else EMPTY_SLOT,
    )
    builder.configure_node(
        out,
        collective_contract_spec(
            sharding=sharding, expansion_mode=expansion_mode, collective_op="allreduce",
            ordered_ranks=group_ranks, source_tag=f"spmd.{group_axis_name}_allreduce",
        ),
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    _record_explain(
        explain, "policy:parallel", node.op_id,
        f"L{layer_idx} {group_axis_name.upper()} allreduce (width={group_size})",
        "requires_tp_reduction", (("axis", group_axis_name), ("group_size", str(group_size))),
    )
    return (node,), out


def emit_scoped_tp_boundary(
    ctx: SpmdContext, x: TensorValue, *, scope: str, direction: ScopedBoundaryDirection,
    layer_idx: int, prefix: str, plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit fine-grained ``scoped_tp`` / ``local_tp`` AllGather, ReduceScatter, or AllReduce."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    dom_slot = spmd_plan.scoped_domain(scope)
    if not dom_slot.present or dom_slot.value.width <= 1:
        return (), x
    dom = dom_slot.value
    ranks = _group_containing(dom.groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))
    cap_decl = build_capture_declaration(rctx.step, x.layout.shape[0], layer_idx)
    canon = dom.scope
    if direction == BoundaryDirection.ENTER.value:
        if dom.entry_collective != CommKind.ALLGATHER.value:
            return (), x
        builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        out = builder.collective(
            x, kind="allgather", axis="tp", group_size=dom.width, dim=0,
            ordered_group_ranks=ranks, name=f"{canon}_local_tp_allgather", capture=cap_decl,
        )
        coll_op: CollectiveOpKind = "allgather"
        phys_in: Slot[tuple[int, ...]] = EMPTY_SLOT
        phys_out: Slot[tuple[int, ...]] = EMPTY_SLOT
        rel = "emits_scoped_tp_gather"
    elif dom.exit_collective == CommKind.REDUCE_SCATTER.value:
        pad_plan = derive_divisible_padding(x.layout.shape[0], dom.width, axis=0)
        builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        out = builder.collective(
            x, kind="reduce_scatter", axis="tp", group_size=dom.width, dim=0, ordered_group_ranks=ranks,
            pad_policy="explicit_pad", padding_plan=Slot.of(pad_plan),
            name=f"{canon}_local_tp_reduce_scatter", capture=cap_decl,
        )
        coll_op = "reduce_scatter"
        phys_in = Slot.of((pad_plan.padded_extent, *x.layout.shape[1:]))
        phys_out = Slot.of((pad_plan.local_padded_extent.value, *x.layout.shape[1:]))
        rel = "emits_scoped_tp_reduce_scatter"
    else:
        return _emit_tp_allreduce(
            rctx, x, axis="tp", group_axis_name=dom.axis, group_size=dom.width, layer_idx=layer_idx,
            stage=stage, prefix=prefix, name=f"{canon}_scoped_tp_allreduce",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=ranks,
            local_tp_width=Slot.of(dom.width) if dom.axis == ParallelAxis.LOCAL_TP.value else EMPTY_SLOT,
            local_tp_stride=Slot.of(dom.stride) if dom.axis == ParallelAxis.LOCAL_TP.value else EMPTY_SLOT,
            capture=cap_decl, explain=explain,
        )
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of(coll_op), comm_group_size=Slot.of(dom.width),
        local_tp_width=Slot.of(dom.width), local_tp_stride=Slot.of(dom.stride),
        local_tp_applied=Slot.of(True), group_ranks=ranks,
    )
    builder.configure_node(
        out,
        collective_contract_spec(
            sharding=sharding, expansion_mode=spmd_plan.hccl_op_expansion_mode,
            collective_op=coll_op, ordered_ranks=ranks, source_tag=f"spmd.scoped_tp.{canon}.{direction}",
            physical_in_shape=phys_in, physical_out_shape=phys_out,
        ),
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    _record_explain(explain, "policy:parallel", node.op_id, f"L{layer_idx} scoped_tp({canon}) {coll_op}", rel, (("width", str(dom.width)),))
    return (node,), out


def _emit_local_sp_shard(
    rctx: ReplicaBuildContext, x: TensorValue, *, prefix: str, name: str, layer_idx: int, stage: int,
    plan: SpmdPlan, pad_plan: ExplicitPaddingPlan, body_view_alias: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Partition a full input into ordered TP chunks, with padding only on the right."""
    tp = plan.tp
    local_rows = pad_plan.local_padded_extent.value
    # Only the leading lane represented by this replica executes the operation.
    split_first = pad_plan.local_valid_extent.present
    storage_rows = local_rows if split_first else pad_plan.padded_extent
    phys_in = (storage_rows, *x.layout.shape[1:])
    phys_out = (local_rows, *x.layout.shape[1:])
    tp_axis = Slot.of(AxisName("tp"))
    owner = plan.lattice.stage_rank(rctx.replica, stage, 0)
    tp_ranks = _group_containing(plan.dp_ep.tp_groups, owner)
    if owner not in tp_ranks or len(tp_ranks) != tp:
        raise ModelingError(f"spmd_shard_invalid_tp_group:{owner}:{tp_ranks}:{tp}")
    row_elements = prod(x.layout.shape[1:])
    # Storage is uniform. Each rank owns only the valid part of its chunk.
    valid_sizes = tuple(
        RankShardSize(rank, max(0, min(local_rows, pad_plan.valid_extent - lane * local_rows)) * row_elements)
        for lane, rank in enumerate(tp_ranks)
    )
    builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
    sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp))
    sharding = OpShardingContract(
        group_axis=tp_axis, comm_axis=tp_axis, comm_group_size=Slot.of(tp),
        tp=Slot.of(tp), sp=Slot.of(True), group_ranks=tp_ranks,
        sequence_parallel=Slot.of(sp_decl), shard_sizes=valid_sizes,
    )
    spec = SsaNodeContractSpec(
        sharding_override=Slot.of(sharding),
        capture=(
            EMPTY_SLOT if rctx.role == ExecutionRole.DRAFT.value and not rctx.capture_decl.present
            else build_capture_declaration(rctx.step, x.layout.shape[0], layer_idx)
        ),
    )
    if split_first and 0 < local_rows - pad_plan.local_valid_extent.value <= tp:
        # moe_utils._pad_tokens_with_cat reuses a slice of the stack's zero
        # block. It is an input to the graph, not a fill op on each step.
        zero_rows = local_rows - pad_plan.local_valid_extent.value
        zeros = builder.input("moe_pad_zeros", (zero_rows, *phys_out[1:]), x.dtype)
        (out_val,) = builder.native_vector(
            ((PortName("x"), x), (PortName("z"), zeros)),
            family=OpFamilyId("tensor_materialization"), name=name,
            native_call=Slot.of(NativeCallDeclaration(
                outputs=(TensorGeometry(PortName("output"), Slot.of(x.dtype), Slot.of(phys_out)),),
            )),
        )
        ports = OpPortContract(
            materialization=Slot.of("cat_zeros"),
            target_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(phys_out), storage_shape=Slot.of(phys_out))),
        )
        builder.configure_node(out_val, replace(spec, ports=Slot.of(ports), padding_plan=Slot.of(pad_plan)))
        return builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx), out_val
    out_val = builder.partition_rows(x, pad_plan, name=name)
    if body_view_alias or (split_first and pad_plan.local_valid_extent.value == local_rows):
        ports_override = OpPortContract(
            alias_of=Slot.of(NodeId(x.producer)),
            materialized=Slot.of(False),
            materialization=Slot.of("view"),
            input_bindings=Slot.of((PortBindingRecord(NodeId(x.producer), PortName(str(x.output))),)),
        )
        builder.configure_node(out_val, replace(spec, ports_override=Slot.of(ports_override)))
    else:
        in_lay = TensorLayoutDeclaration(shape=Slot.of(phys_in), storage_shape=Slot.of(phys_in), format="ND")
        out_lay = TensorLayoutDeclaration(shape=Slot.of(phys_out), storage_shape=Slot.of(phys_out), format="ND")
        in_geom = TensorGeometry(
            PortName("x"), dtype=Slot.of(x.dtype), shape=Slot.of(phys_in), layout=Slot.of(in_lay),
            producer=Slot.of(NodeId(x.producer)) if x.producer else EMPTY_SLOT,
            producer_port=Slot.of(PortName(str(x.output))) if x.producer else EMPTY_SLOT,
        )
        out_geom = TensorGeometry(
            PortName("output"), dtype=Slot.of(x.dtype), shape=Slot.of(phys_out), layout=Slot.of(out_lay),
        )
        ports = OpPortContract(
            source_layout=Slot.of(in_lay), output_layout=Slot.of(out_lay),
            tensor_inputs=(in_geom,), tensor_outputs=(out_geom,),
        )
        if pad_plan.has_padding:
            target = TensorLayoutDeclaration(shape=Slot.of(phys_out), storage_shape=Slot.of(phys_in))
            ports = replace(ports, target_layout=Slot.of(target))
            spec = replace(spec, logical_attrs=Slot.of(LogicalOpAttributes(root_storage_shape=Slot.of(phys_in))))
        builder.configure_node(out_val, replace(spec, ports=Slot.of(ports)))
    return builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx), out_val


def emit_spmd_entry_scatter(
    ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None,
    explain: ExplainAccumulator | None = None, body_view_alias: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Locally shard stage-entry hidden rows into SP/FlashComm1 (zero HCCL)."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, -1, plan)
    if not spmd_plan.sp_enabled or spmd_plan.tp <= 1 or spmd_plan.deferred_sp_layer > 0:
        return (), x
    tp = spmd_plan.tp
    pad_plan = derive_divisible_padding(x.layout.shape[0], tp, axis=0)
    nodes, out_val = _emit_local_sp_shard(
        rctx, x, prefix="" if body_view_alias else prefix, name="sp_shard" if body_view_alias else "sp_entry_scatter",
        layer_idx=-1, stage=stage, plan=spmd_plan, pad_plan=pad_plan, body_view_alias=body_view_alias,
    )
    _record_explain(
        explain, "policy:parallel", nodes[0].op_id,
        f"Stage-entry local SP shard (tp={tp}, pad_after={pad_plan.pad_after})",
        "emits_sp_entry_shard", (("tp", str(tp)), ("valid_tokens", str(pad_plan.valid_extent))),
    )
    return nodes, out_val


def emit_deferred_residual_shard(
    lctx: LayerBuildContext, residual_in: TensorValue, target_rows: int, plan: SpmdPlan,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Shard the residual once when attention enters SP after a replicated prefix."""
    rows = residual_in.layout.shape[0]
    if rows == target_rows:
        return (), residual_in
    pad_plan = derive_divisible_padding(rows, plan.tp, axis=0)
    if not plan.sp_enabled or pad_plan.local_padded_extent.value != target_rows:
        raise ModelingError(f"spmd_deferred_residual_shape_mismatch:{rows}:{plan.tp}:{target_rows}")
    return _emit_local_sp_shard(
        lctx.replica_ctx, residual_in, prefix=lctx.prefix, name="sp_deferred_residual_shard",
        layer_idx=lctx.layer_idx, stage=lctx.stage, plan=plan, pad_plan=pad_plan,
    )


def emit_moe_tp_shard(
    lctx: LayerBuildContext, x: TensorValue, *, name: str, local_rows: int, plan: SpmdPlan,
    split_before_pad: bool,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Shard a replicated MoE input according to the EP dispatch allocation."""
    rows = x.layout.shape[0]
    padded = local_rows * plan.tp
    padding = ExplicitPaddingPlan(
        0, rows, padded, padded - rows, alignment=plan.tp, local_padded_extent=Slot.of(local_rows),
        local_valid_extent=Slot.of(min(rows, local_rows)) if split_before_pad and rows < padded else EMPTY_SLOT,
    )
    return _emit_local_sp_shard(
        lctx.replica_ctx, x, prefix=lctx.prefix, name=name, layer_idx=lctx.layer_idx,
        stage=lctx.stage, plan=plan, pad_plan=padding,
    )


def emit_draft_tp_collective(
    ctx: LayerBuildContext, value: TensorValue, plan: SpmdPlan, *, prefix: str, name: str,
    kind: Literal["allgather", "reduce_scatter"], capture: Slot[PhysicalCaptureDeclaration],
    finalize_output: Slot[Callable[[SsaOpSpec], SsaOpSpec]] = EMPTY_SLOT,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Draft SP boundaries are independent of the target's dense prefix and capture policy."""
    rctx = ctx.replica_ctx
    owner = plan.lattice.stage_rank(rctx.replica, ctx.stage, 0)
    return _emit_sp_collective(
        rctx, value, kind=kind, valid_tokens=rctx.active_tokens, tp=plan.tp, layer_idx=ctx.layer_idx,
        stage=ctx.stage, prefix=prefix, name=name, expansion_mode=plan.hccl_op_expansion_mode,
        group_ranks=_group_containing(plan.dp_ep.tp_groups, owner), capture=capture, explain=None,
        unpad_view=True, view_name=f"{name}_trim", preserve_narrow_alias=True, finalize_output=finalize_output,
    )


def emit_moe_tp_gather(
    lctx: LayerBuildContext, x: TensorValue, *, valid_rows: int, plan: SpmdPlan,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Restore the replicated stream after EP combine and drop the padded tail."""
    rctx = lctx.replica_ctx
    owner = plan.lattice.stage_rank(rctx.replica, lctx.stage, 0)
    return _emit_sp_collective(
        rctx, x, kind="allgather", valid_tokens=valid_rows, tp=plan.tp, layer_idx=lctx.layer_idx,
        stage=lctx.stage, prefix=lctx.prefix, name="moe_sp_gather", expansion_mode=plan.hccl_op_expansion_mode,
        group_ranks=_group_containing(plan.dp_ep.tp_groups, owner),
        capture=build_capture_declaration(rctx.step, valid_rows, lctx.layer_idx), explain=None,
        unpad_view=True, view_name="moe_sp_trim", source_tag="spmd.moe_tp_allgather", preserve_narrow_alias=True,
    )


def _auxiliary_boundaries(rctx: ReplicaBuildContext) -> tuple[int, ...]:
    """Materialized DSpark states are layer inputs, with an optional model exit."""
    spec, aux = rctx.scenario.speculation, rctx.model.auxiliary
    if (spec.method != SpeculationMode.DSPARK.value or not spec.proposal_tokens or not aux.present
            or not aux.value.dspark.present or not rctx.logit_rows
            or not any(v.draft_proposal_tokens > 0 for v in rctx.views)):
        return ()
    draft = aux.value.dspark.value
    if (not draft.uses_fused_context_kv or not draft.independent_context
            or not any(layer.residual_block_size for layer in rctx.model.layer_plans)):
        return ()
    taps = draft.aux_hidden_state_layer_ids
    if taps and (tuple(sorted(taps)) != taps or taps[0] < 1 or taps[-1] > len(rctx.model.layer_plans)
                 or len(taps) * rctx.model.hidden_size != draft.input_width):
        raise ModelingError(f"invalid_materialized_aux_boundaries:{taps}:{draft.input_width}")
    return taps


def emit_auxiliary_capture(
    ctx: LayerBuildContext, x: TensorValue, explain: ExplainAccumulator | None, *, before_sp: bool = False,
) -> tuple[LogicalOpNode, ...]:
    """Read the layer's incoming prefix and valid residual slots without a bank update."""
    if ctx.attention_post.present != before_sp or not ctx.plan.residual_block_size:
        return ()
    rctx, idx = ctx.replica_ctx, ctx.layer_idx
    if idx not in _auxiliary_boundaries(rctx):
        return ()
    if not ctx.attention_input_normalized or x.layout.shape[-1] != rctx.model.hidden_size:
        raise ModelingError(f"auxiliary_capture_requires_attn_res_prefix:{idx}")
    # The target AttnRes already exposes hidden_states + prefix_delta as
    # prefix_out. Only the previous slots are visible, even at a block cut.
    prefix = TensorValue(x.producer, x.dtype, x.layout, "prefix_out", layout_kind="ND")
    tokens, hidden = prefix.layout.shape
    dt, shape = Slot.of(x.dtype), Slot.of(prefix.layout.shape)
    capacity = ceil(len(rctx.model.layer_plans) / ctx.plan.residual_block_size)
    previous = ceil(idx / ctx.plan.residual_block_size)
    inputs = (
        TensorGeometry(PortName("prefix_sum"), dt, shape, producer=Slot.of(NodeId(prefix.producer)),
                       producer_port=Slot.of(PortName(str(prefix.output)))),
        TensorGeometry(PortName("block_residual"), dt, Slot.of((tokens, capacity, hidden))),
        TensorGeometry(PortName("proj_weight"), dt, Slot.of((1, hidden))),
        TensorGeometry(PortName("norm_weight"), dt, Slot.of((hidden,))),
    )
    outputs = tuple(TensorGeometry(PortName(p), dt, shape) for p in ("hidden_states", "prefix_out", "materialized"))
    builder = _make_builder(rctx, prefix=ctx.prefix, layer_idx=idx, stage=ctx.stage)
    call = NativeCallDeclaration(
        abi_id=Slot.of("attn_res_fwd"), implementation=Slot.of("ascend_attn_res_prefix"),
        inputs=inputs, outputs=outputs, native_kinds=("AttnResFwd",),
    )
    result = builder.native_vector(
        ((inputs[0].port, prefix),), family=OpFamilyId("attn_res_prefix"), output_dtype=dt,
        native_call=Slot.of(call), name="aux_attn_res", capture=build_capture_declaration(rctx.step, tokens, idx),
    )
    params = AttnResParams(capacity, previous, hidden * capacity, fused_chain=True, save_materialized=True)
    builder.configure_node(result[0], SsaNodeContractSpec(
        source_boundary=Slot.of("kernel"), clear_native_implementation=True,
        ports_override=Slot.of(OpPortContract(
            tensor_inputs=inputs, tensor_outputs=outputs, primary_output=Slot.of(outputs[0].port),
        )),
        lowering=Slot.of(OpLoweringContract(
            native_kind=Slot.of(SymbolName("AttnResFwd")), implementation=Slot.of("ascend_attn_res_prefix"),
            program_execution=Slot.of(NativeProgramExecution(submitted_kernels=Slot.of(1))),
        )),
        kernels_override=Slot.of(KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(
            variant="attn_res_prefix", tokens=tokens, hidden_size=hidden, dtype=x.dtype, attn_res=Slot.of(params),
        )))),
    ))
    _record_explain(explain, "policy:model_structure", result[2].producer, f"L{idx} materialized residual",
                    "emits_attn_res", (("valid_blocks", str(previous)),))
    return builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=idx)


def _auxiliary_values(rctx: ReplicaBuildContext, rows: int, taps: tuple[int, ...]) -> tuple[TensorValue, ...]:
    layout = TensorLayout.contiguous((rows, rctx.model.hidden_size))
    result: list[TensorValue] = []
    start = sum(rctx.scenario.parallel.pp_layer_partition[:rctx.stage])
    for boundary in taps:
        if boundary < start:
            # A divisible remote activation can be split locally by a
            # dense row alias. A tail needs the explicit padded shard.
            padded = rows < rctx.active_tokens and rctx.active_tokens % rctx.scenario.parallel.tp != 0
            source = f"s{rctx.stage}.aux_{boundary}" + ("_shard" if padded else "")
            full = layout if padded else TensorLayout.contiguous((rctx.active_tokens, rctx.model.hidden_size))
            remote = TensorValue(source, rctx.act_dtype, full, "output", layout_kind="ND")
            result.append(remote.narrow(axis=0, start=0, length=rows))
            continue
        final = boundary == len(rctx.model.layer_plans)
        source = "final.attn_res_fwd" if final else f"s{rctx.stage}.l{boundary}.aux_attn_res"
        result.append(TensorValue(source, rctx.act_dtype, layout, "hidden_states" if final else "materialized",
                                  layout_kind="ND"))
    return tuple(result)


def bind_auxiliary_caller(node: SsaOpSpec, rctx: ReplicaBuildContext, *, sequence_parallel: bool) -> SsaOpSpec:
    """Publish tensor-list provenance at the same time as the concatenation."""
    source = rctx.scenario.stack_profile.auxiliary_concat_source(sequence_parallel=sequence_parallel)
    return replace(node, logical_attrs=replace(
        node.logical_attrs, source=Slot.of(source), source_views=node.ports.tensor_inputs,
    ))


def pack_hidden_states(
    builder: LogicalGraphBuilder, values: tuple[TensorValue, ...], capture: Slot[PhysicalCaptureDeclaration],
    *, name: str = "aux_pack",
) -> TensorValue:
    """Materialize equally shaped caller tensors in the supplied column order."""
    rows, width = values[0].layout.shape
    dtype = values[0].dtype
    if any(v.dtype != dtype or v.layout.shape != (rows, width) for v in values):
        raise ModelingError("auxiliary_capture_source_shape_mismatch")
    shape = rows, len(values) * width
    views = tuple(TensorGeometry(
        PortName(f"state{i}"), Slot.of(dtype), Slot.of((rows, width)),
        Slot.of(TensorLayoutDeclaration(shape=Slot.of(v.layout.shape), storage_shape=Slot.of(v.layout.storage_shape))),
        producer=Slot.of(NodeId(v.producer)), producer_port=Slot.of(PortName(str(v.output))),
    ) for i, v in enumerate(values))
    # aclnnCat takes a tensor list. The ABI snapshot records its two-
    # element signature. Retain every source in SSA for variadic callers.
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",),
        inputs=views[:2], outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape)),),
    )
    packed, = builder.native_vector(
        tuple((p.port, v) for p, v in zip(views, values, strict=True)), family=OpFamilyId("tensor_materialization"),
        native_call=Slot.of(call), name=name, capture=capture,
    )
    size = float(tensor_bytes(shape, dtype))
    builder.configure_node(packed, SsaNodeContractSpec(
        ports_override=Slot.of(OpPortContract(
            materialization_reason=Slot.of("concatenate"), source_views=views, tensor_inputs=views,
            tensor_outputs=call.outputs, materialized=Slot.of(True), primary_output=Slot.of(call.outputs[0].port),
        )),
        logical_attrs=Slot.of(LogicalOpAttributes(native_kind=Slot.of(SymbolName("ConcatD")))),
        lowering=Slot.of(OpLoweringContract(
            native_kind=Slot.of(SymbolName("ConcatD")), native_implementation=Slot.of(call),
            semantic_family=Slot.of(OpFamilyId("tensor_materialization")),
            resource_work=Slot.of(ResourceWorkTerms(
                mte2_aiv_bytes=size, mte3_bytes=size, hbm_read_bytes=size, hbm_write_bytes=size,
            )),
        )),
    ))
    return packed


def materialized_draft_features(
    rctx: ReplicaBuildContext, builder: LogicalGraphBuilder, capture: Slot[PhysicalCaptureDeclaration],
) -> Slot[TensorValue]:
    """Bind the drafter to the target capture, including the SP exit's gathered columns."""
    taps = _auxiliary_boundaries(rctx)
    if not taps:
        return EMPTY_SLOT
    if _resolve_sp_and_tp_mode(rctx.step)[2] == TpCommMode.FLASHCOMM1_SP:
        shape = rctx.active_tokens, len(taps) * rctx.model.hidden_size
        return Slot.of(TensorValue("exit.aux_features", rctx.act_dtype, TensorLayout.contiguous(shape), "output",
                                   layout_kind="ND"))
    return Slot.of(pack_hidden_states(builder, _auxiliary_values(rctx, rctx.active_tokens, taps), capture))


def emit_spmd_close_sp(
    ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None,
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Close SP/FlashComm1 sharded stream via final AllGather before ``lm_head``."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, -1, plan)
    if not spmd_plan.sp_enabled or spmd_plan.tp <= 1:
        return (), x
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))
    taps = _auxiliary_boundaries(rctx)
    packed: tuple[LogicalOpNode, ...] = ()
    if taps:
        b = _make_builder(rctx, prefix=prefix, layer_idx=-1, stage=stage)
        aux = _auxiliary_values(rctx, x.layout.shape[0], taps)
        x = pack_hidden_states(b, (x, *aux), build_capture_declaration(rctx.step, x.layout.shape[0], -1))
        packed = b.emit_logical_nodes(
            stage=stage, requests=rctx.request_ids, layer_idx=-1,
            configure=lambda n: bind_auxiliary_caller(n, rctx, sequence_parallel=True),
        )
    gathered, full = _emit_sp_collective(
        rctx, x, kind="allgather", valid_tokens=rctx.active_tokens, tp=spmd_plan.tp, layer_idx=-1,
        stage=stage, prefix=prefix, name="sp_close_allgather",
        expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
        capture=build_capture_declaration(rctx.step, rctx.active_tokens, -1), explain=explain,
        unpad_view=True, emit_input_affine_realization=True,
    )
    if not taps:
        return gathered, full
    split = _make_builder(rctx, prefix=prefix, layer_idx=-1, stage=stage)
    hidden = rctx.model.hidden_size
    main = split.narrow(full, axis=1, start=0, length=hidden)
    split.materialize_view(split.narrow(full, axis=1, start=hidden, length=len(taps) * hidden), name="aux_features")
    features = split.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=-1)
    return (*packed, *gathered, *features), main


def _emit_dp_ep_transition(
    ctx: SpmdContext, x: TensorValue, *, comm_stage: Literal["dispatch", "combine"],
    layer_idx: int, prefix: str, local_rows: int | None = None,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    dp_ep = spmd_plan.dp_ep
    if dp_ep.ep_transport == CommKind.NONE.value:
        return (), x
    if layer_plan is not None and not layer_plan.uses_moe:
        return (), x

    owner_rank = spmd_plan.lattice.stage_rank(rctx.replica, stage, 0)
    ep_ranks = _group_containing(dp_ep.ep_groups, owner_rank)
    dp_ranks = _group_containing(dp_ep.dp_groups, owner_rank)
    top_k = (layer_plan.top_k if layer_plan is not None and layer_plan.top_k > 0 else rctx.model.top_k) or 1
    num_experts = (layer_plan.num_experts if layer_plan is not None and layer_plan.num_experts > 0 else rctx.model.num_experts) or dp_ep.ep
    is_dispatch = comm_stage == CommStage.DISPATCH.value
    default_rows = (
        derive_divisible_padding(rctx.active_tokens, spmd_plan.tp, axis=0).local_padded_extent.value
        if spmd_plan.sp_enabled and spmd_plan.tp > 1 and rctx.active_tokens > 0
        else rctx.active_tokens
    )
    target_rows = max(1, x.layout.shape[0] * top_k) if is_dispatch else (local_rows if local_rows is not None else default_rows)
    cap_decl = build_capture_declaration(rctx.step, target_rows, layer_idx)
    builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
    phys_in: Slot[tuple[int, ...]] = EMPTY_SLOT
    phys_out: Slot[tuple[int, ...]] = EMPTY_SLOT

    if dp_ep.ep_transport == CommKind.ALLGATHER.value:
        axis: MeshAxisName = "dp" if dp_ep.dp > 1 and dp_ep.ep <= 1 else "ep"
        width, ranks = (dp_ep.dp, dp_ranks) if axis == ParallelAxis.DP.value else (dp_ep.ep, ep_ranks)
        if is_dispatch:
            out = builder.collective(x, kind="allgather", axis=axis, group_size=width, dim=0, ordered_group_ranks=ranks, name="dp_to_ep_allgather", capture=cap_decl)
            coll_kind: CollectiveOpKind = "allgather"
        else:
            pad_plan = derive_divisible_padding(x.layout.shape[0], width, axis=0)
            out = builder.collective(
                x, kind="reduce_scatter", axis=axis, group_size=width, dim=0, ordered_group_ranks=ranks,
                pad_policy="explicit_pad", padding_plan=Slot.of(pad_plan), name="ep_to_dp_reduce_scatter", capture=cap_decl,
            )
            phys_in = Slot.of((pad_plan.padded_extent, *x.layout.shape[1:]))
            phys_out = Slot.of((pad_plan.local_padded_extent.value, *x.layout.shape[1:]))
            coll_kind = "reduce_scatter"
        abi_kind: Literal["allgather", "alltoall", "mc2"] = "allgather"
    elif dp_ep.ep_transport == CommKind.ALLTOALL.value:
        axis, width, ranks, coll_kind, abi_kind = "ep", dp_ep.ep, ep_ranks, "alltoall", "alltoall"
        out = builder.collective(
            x, kind="alltoall", axis="ep", group_size=dp_ep.ep, dim=0, ordered_group_ranks=ep_ranks,
            received_extent=Slot.of(target_rows), name="dp_to_ep_alltoall" if is_dispatch else "ep_to_dp_alltoall", capture=cap_decl,
        )
    else:
        axis, width, ranks, coll_kind, abi_kind = "ep", dp_ep.ep, ep_ranks, "alltoall", "mc2"
        (out,) = builder.moe_transport(
            x, kind="mc2_protocol", axis="ep", world_size=dp_ep.ep, stage=comm_stage,
            output_rows=Slot.of(target_rows), name="dp_to_ep_mc2_dispatch" if is_dispatch else "ep_to_dp_mc2_combine", capture=cap_decl,
        )

    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)), collective=Slot.of(coll_kind),
        comm_group_size=Slot.of(width), dp=Slot.of(dp_ep.dp), ep=Slot.of(dp_ep.ep),
        ep_transport_mode=Slot.of(True), group_ranks=ranks,
    )
    builder.configure_node(
        out,
        collective_contract_spec(
            sharding=sharding, expansion_mode=dp_ep.hccl_op_expansion_mode, collective_op=coll_kind,
            ordered_ranks=ranks, source_tag=f"spmd.dp_ep.{comm_stage}.{abi_kind}",
            physical_in_shape=phys_in, physical_out_shape=phys_out,
        ),
    )
    builder.configure_node(
        out,
        SsaNodeContractSpec(
            logical_attrs=Slot.of(LogicalOpAttributes(
                abi=Slot.of(LogicalAbiDeclaration(moe_transport_kind=Slot.of(abi_kind), comm_stage=Slot.of(comm_stage))),
                ep=Slot.of(dp_ep.ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_experts),
            )),
        ),
    )
    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    _record_explain(
        explain, "policy:moe_comm", node.op_id,
        f"L{layer_idx} DP/EP {comm_stage} ({dp_ep.ep_transport}, ep={dp_ep.ep})",
        f"emits_dp_ep_{comm_stage}",
        (("transport", dp_ep.ep_transport), ("hccl_op_expansion_mode", dp_ep.hccl_op_expansion_mode)),
    )
    return (node,), out


def emit_dp_to_ep_dispatch(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit Attention-DP -> MoE-EP domain transition (``allgather`` / ``alltoall`` / ``mc2``)."""
    return _emit_dp_ep_transition(ctx, x, comm_stage="dispatch", layer_idx=layer_idx, prefix=prefix, plan=plan, explain=explain)


def emit_ep_to_dp_combine(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str, local_rows: int | None = None,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit MoE-EP -> Attention-DP reverse transition (``reduce_scatter`` / ``alltoall`` / ``mc2``)."""
    return _emit_dp_ep_transition(ctx, x, comm_stage="combine", layer_idx=layer_idx, prefix=prefix, local_rows=local_rows, plan=plan, explain=explain)


def emit_spmd_pre_attn(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None, input_sharded: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit pre-attention SPMD obligations (SP/FlashComm1 AllGather, scoped_tp, PCP/DCP)."""
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    nodes: list[LogicalOpNode] = []
    cur = x
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, layer_idx)
    owner_rank = spmd_plan.lattice.stage_rank(rctx.replica, stage, 0)

    if isinstance(ctx, LayerBuildContext):
        nodes.extend(emit_auxiliary_capture(ctx, x, explain, before_sp=True))
    deferred_pre = spmd_plan.deferred_sp_layer > 0 and 0 <= layer_idx <= spmd_plan.deferred_sp_layer
    if spmd_plan.sp_enabled and spmd_plan.tp > 1 and input_sharded and not deferred_pre:
        non_hoisted = layer_plan is not None and (
            layer_plan.hyper_connections or layer_plan.hc_lowrank > 0 or layer_plan.residual_block_size > 0
        )
        sp_nodes, cur = _emit_sp_collective(
            rctx, cur, kind="allgather", valid_tokens=rctx.active_tokens, tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_pre_attn_allgather",
            expansion_mode=spmd_plan.hccl_op_expansion_mode,
            group_ranks=_group_containing(spmd_plan.dp_ep.tp_groups, owner_rank),
            capture=cap_decl, explain=explain, preserve_narrow_alias=non_hoisted,
            unpad_view=isinstance(ctx, LayerBuildContext) and ctx.attention_input_normalized,
            view_name="sp_pre_attn_view",
        )
        nodes.extend(sp_nodes)
    else:
        scoped_nodes, cur = emit_scoped_tp_boundary(
            ctx, cur, scope="attention", direction="enter", layer_idx=layer_idx,
            prefix=prefix, plan=spmd_plan, explain=explain,
        )
        nodes.extend(scoped_nodes)

    cp_nodes, cur = emit_cp_pre_attn(
        rctx, cur, cp_plan=spmd_plan.cp_plan, layer_plan=layer_plan,
        layer_idx=layer_idx, prefix=prefix, stage=stage, capture=cap_decl, explain=explain,
    )
    nodes.extend(cp_nodes)
    return tuple(nodes), cur


def emit_spmd_post_attn(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Reduce the projected hidden state. KV partials merge before the output projection."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    nodes: list[LogicalOpNode] = []
    cur = x
    cap_decl = build_capture_declaration(rctx.step, x.layout.shape[0], layer_idx)
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))

    if spmd_plan.scoped_domain("attention").present:
        scoped_nodes, cur = emit_scoped_tp_boundary(
            ctx, cur, scope="attention", direction="exit", layer_idx=layer_idx,
            prefix=prefix, plan=spmd_plan, explain=explain,
        )
        nodes.extend(scoped_nodes)
        return tuple(nodes), cur

    deferred_dense = spmd_plan.deferred_sp_layer > 0 and 0 <= layer_idx < spmd_plan.deferred_sp_layer
    if spmd_plan.uses_flashcomm1_sp and not deferred_dense:
        rs_nodes, cur = _emit_sp_collective(
            rctx, cur, kind="reduce_scatter", valid_tokens=cur.layout.shape[0], tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_post_attn_reduce_scatter",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
        nodes.extend(rs_nodes)
    elif spmd_plan.tp_comm_mode == TpCommMode.ALLREDUCE or (spmd_plan.uses_flashcomm1_sp and deferred_dense):
        ar_nodes, cur = _emit_tp_allreduce(
            rctx, cur, axis="tp", group_axis_name="tp", group_size=spmd_plan.tp, layer_idx=layer_idx,
            stage=stage, prefix=prefix, name="attn_allreduce",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
        nodes.extend(ar_nodes)
    return tuple(nodes), cur


def emit_spmd_pre_ffn(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit pre-FFN SPMD obligations (dense SP AllGather, scoped_tp mlp, or MoE DP->EP)."""
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    is_moe_layer = layer_plan is not None and layer_plan.uses_moe
    if is_moe_layer and spmd_plan.dp_ep.ep_transport != CommKind.NONE.value:
        return emit_dp_to_ep_dispatch(ctx, x, layer_idx=layer_idx, prefix=prefix, plan=spmd_plan, explain=explain)
    if spmd_plan.scoped_domain("mlp").present:
        return emit_scoped_tp_boundary(
            ctx, x, scope="mlp", direction="enter", layer_idx=layer_idx, prefix=prefix, plan=spmd_plan, explain=explain,
        )
    deferred_dense = spmd_plan.deferred_sp_layer > 0 and 0 <= layer_idx < spmd_plan.deferred_sp_layer
    if spmd_plan.sp_enabled and spmd_plan.tp > 1 and not is_moe_layer and not deferred_dense:
        tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))
        return _emit_sp_collective(
            rctx, x, kind="allgather", valid_tokens=rctx.active_tokens, tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_pre_ffn_allgather",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=build_capture_declaration(rctx.step, rctx.active_tokens, layer_idx), explain=explain,
            unpad_view=True, structure_block=Slot.of("ffn"),
        )
    return (), x


def emit_spmd_post_ffn(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit post-FFN SPMD obligations (scoped_tp mlp, EP->DP combine, SP ReduceScatter, or TP AllReduce)."""
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    cap_decl = build_capture_declaration(rctx.step, x.layout.shape[0], layer_idx)
    owner_rank = spmd_plan.lattice.stage_rank(rctx.replica, stage, 0)
    is_moe_layer = layer_plan is not None and layer_plan.uses_moe

    if is_moe_layer and spmd_plan.dp_ep.ep_transport != CommKind.NONE.value:
        comb_nodes, cur = emit_ep_to_dp_combine(ctx, x, layer_idx=layer_idx, prefix=prefix, plan=spmd_plan, explain=explain)
        if spmd_plan.etp > 1:
            etp_nodes, cur = _emit_tp_allreduce(
                rctx, cur, axis="tp", group_axis_name="etp", group_size=spmd_plan.etp, layer_idx=layer_idx,
                stage=stage, prefix=prefix, name="moe_etp_allreduce",
                expansion_mode=spmd_plan.hccl_op_expansion_mode,
                group_ranks=_group_containing(spmd_plan.dp_ep.expert_tp_groups, owner_rank),
                capture=cap_decl, explain=explain,
            )
            return (*comb_nodes, *etp_nodes), cur
        return comb_nodes, cur

    if spmd_plan.scoped_domain("mlp").present:
        return emit_scoped_tp_boundary(
            ctx, x, scope="mlp", direction="exit", layer_idx=layer_idx, prefix=prefix, plan=spmd_plan, explain=explain,
        )
    deferred_dense = spmd_plan.deferred_sp_layer > 0 and 0 <= layer_idx < spmd_plan.deferred_sp_layer
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, owner_rank)
    if spmd_plan.uses_flashcomm1_sp and not deferred_dense:
        return _emit_sp_collective(
            rctx, x, kind="reduce_scatter", valid_tokens=x.layout.shape[0], tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_post_ffn_reduce_scatter",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
    if spmd_plan.tp_comm_mode == TpCommMode.ALLREDUCE or (spmd_plan.uses_flashcomm1_sp and deferred_dense):
        return _emit_tp_allreduce(
            rctx, x, axis="tp", group_axis_name="tp", group_size=spmd_plan.tp, layer_idx=layer_idx,
            stage=stage, prefix=prefix, name="ffn_allreduce",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
    return (), x


def _emit_pp_p2p_node(
    rctx: ReplicaBuildContext, x: TensorValue, *, direction: Literal["send", "recv"],
    src_stage: int, dst_stage: int, node_stage: int, micro_batch_idx: int, prefix: str,
    spmd_plan: SpmdPlan, capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
    transfer_shape: tuple[int, ...] | None = None,
    dependency: str = "",
) -> tuple[LogicalOpNode, TensorValue]:
    peer_ranks = (
        spmd_plan.lattice.stage_rank(rctx.replica, src_stage, 0),
        spmd_plan.lattice.stage_rank(rctx.replica, dst_stage, 0),
    )
    pair_id = f"pp:mb{micro_batch_idx}:s{src_stage}_to_s{dst_stage}"
    if dependency:
        pair_id = f"{pair_id}:{dependency}"
    comm_id = CommunicatorId(pair_id)
    stem = dependency or f"pp_{direction}_mb{micro_batch_idx}_s{src_stage}_to_s{dst_stage}"
    op_id = f"{prefix}.{stem}" if prefix else stem
    shape = x.layout.shape if transfer_shape is None else transfer_shape
    nbytes = tensor_bytes(shape, x.dtype)
    pp_axis = Slot.of(AxisName("pp"))
    sharding = OpShardingContract(
        group_axis=pp_axis, comm_axis=pp_axis, collective=Slot.of(direction), collective_id=Slot.of(comm_id),
        reverse_of_collective=Slot.of(comm_id) if direction == BoundaryDirection.RECV.value else EMPTY_SLOT,
        comm_group_size=Slot.of(2), source_stage=Slot.of(src_stage),
        destination_stage=Slot.of(dst_stage), group_ranks=peer_ranks,
        wire_bytes=Slot.of(float(nbytes)),
    )
    execution, _ = collective_execution_components(
        expansion_mode=spmd_plan.hccl_op_expansion_mode,
        collective_op=direction, ordered_ranks=peer_ranks, source_tag=f"spmd.pp_{direction}",
        call_id=Slot.of(pair_id), communicator_id=Slot.of(comm_id),
    )
    node = LogicalOpNode(
        op_id=op_id, semantic_kind="pp_p2p", layer_idx=-1, role=rctx.role,
        logical_inputs=(TensorSpec(str(x.output) if x.producer else "x", shape, x.dtype, nbytes),),
        logical_outputs=(TensorSpec("output", shape, x.dtype, nbytes),),
        data_deps=(x.producer,) if x.producer else (), control_deps=(), quant_role="collective",
        semantics=Slot.of(CollectiveSemantics(collective_kind=direction, comm_domain="pp", ordered_group_ranks=peer_ranks)),
        input_producers=((0, x.producer, str(x.output)),) if x.producer else (),
        logical_attrs=LogicalOpAttributes(
            group_axis=pp_axis, world_size=Slot.of(2), comm_dtype=Slot.of(x.dtype),
            destination_stage=Slot.of(dst_stage),
        ),
        sharding=sharding, execution=execution, stage=node_stage, requests=rctx.request_ids,
        capture=capture, capture_intent=Slot.of(rctx.capture_intent),
    )
    _record_explain(
        explain, "policy:parallel", op_id,
        f"PP {direction} mb={micro_batch_idx} s{src_stage}->s{dst_stage}",
        f"emits_pp_{direction}", (("src_stage", str(src_stage)), ("dst_stage", str(dst_stage))),
    )
    return node, TensorValue(op_id, x.dtype, TensorLayout.contiguous(shape), "output", layout_kind="ND")


def emit_draft_proposal_return(
    ctx: ReplicaBuildContext, *, widths: tuple[int, ...], head: NodeId,
    explain: ExplainAccumulator, preparing: bool,
) -> tuple[LogicalOpNode, ...]:
    """Send the caller's packed sample IDs from the draft head to the first PP stage."""
    if ctx.scenario.parallel.pp == 1:
        return ()
    live = tuple((v.request_id, n) for v, n in zip(ctx.views, widths, strict=True) if n > 0 and not v.padding)
    if not live:
        return ()
    # The draft head publishes logits. The sampler owns the ID buffer, so
    # its completion is ordered after the head without aliasing those logits.
    shape = (sum(n for _, n in live),)
    ids = TensorValue("", DTypeCode.INT64, TensorLayout.contiguous(shape), "proposal_ids", layout_kind="ND")
    send, _ = _emit_pp_p2p_node(
        replace(ctx, role="draft", request_ids=tuple(r for r, _ in live)), ids, direction="send",
        src_stage=ctx.stage, dst_stage=0, node_stage=ctx.stage, micro_batch_idx=0,
        prefix="", spmd_plan=plan_spmd_sharding(ctx.step), capture=EMPTY_SLOT, explain=explain,
        dependency="draft_prefill_proposal_transfer" if preparing else "draft_proposal_transfer",
    )
    return (replace(send, control_deps=(head.value,), is_component_exit=True),)


def _emit_pp_tp_gather_node(
    rctx: ReplicaBuildContext, mid: TensorValue, *, full_shape: tuple[int, ...],
    dst_stage: int, spmd_plan: SpmdPlan, capture: Slot[PhysicalCaptureDeclaration],
    publication_id: str = "",
) -> tuple[LogicalOpNode, TensorValue]:
    tp = spmd_plan.tp
    op_id = publication_id or f"{mid.producer}.tp_gather"
    send_shape = mid.layout.shape
    send_bytes = tensor_bytes(send_shape, mid.dtype)
    full_bytes = tensor_bytes(full_shape, mid.dtype)
    tp_axis = Slot.of(AxisName("tp"))
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, dst_stage, 0))
    sharding = OpShardingContract(
        group_axis=tp_axis, comm_axis=tp_axis, collective=Slot.of("allgather"),
        comm_group_size=Slot.of(tp), steps=Slot.of(tp - 1),
        wire_bytes=Slot.of(float((tp - 1) * send_bytes)), group_ranks=tp_ranks,
    )
    execution, _ = collective_execution_components(
        expansion_mode=spmd_plan.hccl_op_expansion_mode,
        collective_op="allgather", ordered_ranks=tp_ranks, source_tag="spmd.pp_tp_gather",
    )
    node = LogicalOpNode(
        op_id=op_id, semantic_kind="allgather", layer_idx=-1, role=rctx.role,
        logical_inputs=(TensorSpec(str(mid.output), send_shape, mid.dtype, send_bytes),),
        logical_outputs=(TensorSpec("output", full_shape, mid.dtype, full_bytes),),
        data_deps=(mid.producer,), control_deps=(), quant_role="collective",
        semantics=Slot.of(CollectiveSemantics(collective_kind="allgather", comm_domain="tp", ordered_group_ranks=tp_ranks)),
        input_producers=((0, mid.producer, str(mid.output)),),
        logical_attrs=LogicalOpAttributes(
            group_axis=tp_axis, world_size=Slot.of(tp), comm_dtype=Slot.of(mid.dtype),
        ),
        sharding=sharding, execution=execution, stage=dst_stage, requests=rctx.request_ids,
        capture=capture, capture_intent=Slot.of(rctx.capture_intent),
    )
    return node, TensorValue(op_id, mid.dtype, TensorLayout.contiguous(full_shape), "output", layout_kind="ND")


def _validate_pp_pair(src: int, dst: int, pp: int, tag: str) -> tuple[int, int]:
    if not (0 <= src < dst < pp):
        raise ModelingError(f"spmd_pp_invalid_{tag}_stages:src={src}:dst={dst}:pp={pp}")
    return src, dst


@dataclass(frozen=True, slots=True)
class SharedAttentionBoundary:
    """Live selection and page owners at a pipeline cut in the decoder."""

    caches: tuple[int, ...]
    topk: tuple[int, ...]
    candidates: tuple[int, ...]


def shared_attention_boundary(rctx: ReplicaBuildContext, start: int) -> SharedAttentionBoundary:
    """Use the same downstream liveness test for send, forwarding and import."""
    downstream = tuple(
        layer for layer in rctx.model.layer_plans[start:] if layer.uses_latent_mqa
        and layer.uses_window_compressed_cache and layer.index_input == IndexInput.COMPRESSED
    )
    topk = {p.topk_owner_layer_id for p in downstream if 0 <= p.topk_owner_layer_id < start}
    candidates = {
        p.candidate_source_layer_id for p in downstream
        if p.owns_topk and p.candidate_filter and 0 <= p.candidate_source_layer_id < start
    }
    if len(topk) > 1 or len(candidates) > 1:
        raise ModelingError(f"pp_shared_selection_multiple_live_owners:{start}")
    caches = {p.kv_owner_layer_id for p in downstream if 0 <= p.kv_owner_layer_id < start}
    return SharedAttentionBoundary(tuple(sorted(caches)), tuple(topk), tuple(candidates))


@dataclass(frozen=True, slots=True)
class SharedCachePlane:
    """One physical page plane in the cache update payload."""

    name: Literal["long_kv", "index_k", "index_scale"]
    source: str
    port: str
    dtype: DTypeCode
    width: int

    @property
    def cache_kind(self) -> op_enums.CacheKind:
        """Keep the imported scale page separate from the index keys."""
        if self.name == MlaPlane.LONG_KV.value:
            return "latent"
        if self.name == MlaPlane.INDEX_SCALE.value:
            return "index_scale_store"
        return "index_store"

    @property
    def wire_dtype(self) -> DTypeCode:
        # ScatterNdUpdateSk addresses packed pages as INT8. Use that
        # byte view for the whole copy (no arithmetic or conversion).
        return DTypeCode.INT8 if self.dtype == DTypeCode.UINT8 else self.dtype


def shared_cache_planes(rctx: ReplicaBuildContext, owner: int) -> tuple[SharedCachePlane, ...]:
    """Transport the packed cache bytes, including interleaved long-KV scales."""
    layer = rctx.model.layer_plans[owner]
    width, key_dim = layer.kv_lora_rank, layer.index_dim
    if rctx.model.quant.present and rctx.model.quant.value.index_dtype == QuantPreset.MXFP4:
        if width % 16 or key_dim % 32:
            raise ModelingError(f"pp_packed_cache_invalid_groups:{width}:{key_dim}")
        return (
            SharedCachePlane("long_kv", "compressed_cache_store", "output", DTypeCode.UINT8, width // 2 + 2 * (width // 16)),
            SharedCachePlane("index_k", "index_cache_store", "key_cache", DTypeCode.UINT8, key_dim // 2),
            SharedCachePlane("index_scale", "index_cache_store", "index_scales", DTypeCode.UINT8, key_dim // 32),
        )
    return (
        SharedCachePlane("long_kv", "compressed_cache_store", "output", rctx.act_dtype, width),
        SharedCachePlane("index_k", "index_cache_store", "output", DTypeCode.INT8, key_dim),
        SharedCachePlane("index_scale", "index_scale_store", "output", DTypeCode.FP16, 1),
    )


def _auxiliary_transfers(
    rctx: ReplicaBuildContext, plan: SpmdPlan, src: int, dst: int, micro_batch_idx: int,
    cap: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
) -> tuple[LogicalOpNode, ...]:
    """Forward earlier captures. A capture at the cut is owned by the receiving layer."""
    start = plan.pp_schedule.stage_layer_ranges[dst][0]
    taps = tuple(dict.fromkeys((t for t in _auxiliary_boundaries(rctx) if t < start), True))
    if not taps:
        return ()
    sp = plan.uses_flashcomm1_sp
    shape = rctx.active_tokens, rctx.model.hidden_size
    padding = derive_divisible_padding(shape[0], plan.tp, axis=0)
    nodes: list[LogicalOpNode] = []
    for tap in taps:
        if plan.stage_for_layer(tap) < src:
            value = TensorValue(f"s{src}.aux_{tap}", rctx.act_dtype, TensorLayout.contiguous(shape),
                                "output", layout_kind="ND")
        else:
            rows = padding.local_padded_extent.value if sp else shape[0]
            value, = _auxiliary_values(replace(rctx, stage=src), rows, (tap,))
            if sp:
                gathered, value = _emit_sp_collective(
                    rctx, value, kind="allgather", valid_tokens=shape[0], tp=plan.tp, layer_idx=-1, stage=src,
                    prefix=f"s{src}", name=f"aux_{tap}_gather", expansion_mode=plan.hccl_op_expansion_mode,
                    group_ranks=_group_containing(plan.dp_ep.tp_groups, plan.lattice.stage_rank(rctx.replica, src, 0)),
                    capture=cap, explain=explain, unpad_view=True,
                )
                nodes.extend(gathered)
        sliced = not sp and plan.tp > 1 and prod(shape) % plan.tp == 0
        name = f"aux_{tap}"
        send, imported = _emit_pp_p2p_node(
            rctx, value, direction="send", src_stage=src, dst_stage=dst, node_stage=src, micro_batch_idx=micro_batch_idx,
            prefix=f"s{dst}", spmd_plan=plan, capture=cap, explain=explain,
            transfer_shape=(1, prod(shape) // plan.tp) if sliced else shape,
            dependency=f"{name}.shard" if sliced else name,
        )
        nodes.append(send)
        if sliced:
            gather, _ = _emit_pp_tp_gather_node(
                rctx, imported, full_shape=shape, dst_stage=dst, spmd_plan=plan, capture=cap,
                publication_id=f"s{dst}.{name}",
            )
            nodes.append(gather)
        elif sp and padding.has_padding and dst == plan.pp - 1:
            shard, _ = _emit_local_sp_shard(
                rctx, imported, prefix=f"s{dst}", name=f"{name}_shard", layer_idx=-1,
                stage=dst, plan=plan, pad_plan=padding,
            )
            nodes.extend(shard)
    return tuple(nodes)


def _shared_attention_transfers(
    rctx: ReplicaBuildContext, plan: SpmdPlan, src: int, dst: int, micro_batch_idx: int,
    cap: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator | None,
) -> tuple[LogicalOpNode, ...]:
    """Forward live compressed state once per boundary, including through non-consuming stages."""
    start = plan.pp_schedule.stage_layer_ranges[dst][0]
    layers = rctx.model.layer_plans
    boundary = shared_attention_boundary(rctx, start)
    prefix = f"s{dst}.l{start}"
    previous = f"s{src}.l{plan.pp_schedule.stage_layer_ranges[src][0]}"
    nodes: list[LogicalOpNode] = []

    def transfer(owner: int, name: str, producer: str, port: str, dtype: DTypeCode, shape: tuple[int, ...],
                 plane: SharedCachePlane | None = None) -> None:
        forwarded = plan.stage_for_layer(owner) < src
        if forwarded:
            pid = f"{previous}.{plane.name}_{owner}_import" if plane else f"{previous}.{name}"
            port = "output"
        else:
            pid = f"s{src}.l{owner}.{producer}"
        value = TensorValue(pid, dtype, TensorLayout.contiguous(shape), port, layout_kind="ND")
        if plane is not None:
            # Gated-ring index pages expose typed FP4 and E8M0 operands to
            # QLI. PP exports the same bytes, with two FP4 lanes per byte.
            key = port == "key_cache"
            source_dtype = DTypeCode.FP4_E2M1 if key else (DTypeCode.FP8_E8M0 if port == "index_scales" else dtype)
            dims = (*shape[:-1], shape[-1] * 2) if key else shape
            if tensor_bytes(dims, source_dtype) != tensor_bytes(shape, plane.wire_dtype):
                raise ModelingError(f"pp_index_wire_view_byte_mismatch:{dims}:{shape}")
            b = _make_builder(rctx, prefix=prefix, layer_idx=-1, stage=src)
            # The gather reads the resident plane after the producer's
            # scatter. The producer output contains only the valid rows.
            # The external cache spans the whole allocation, including
            # rows retained from earlier decode steps.
            source = b.input(f"s{src}.l{owner}.{plane.name}", shape, plane.wire_dtype)
            # Gather from flat slots, padding invalid positions with zero.
            # The output buffer remains token-major even if no group closed.
            slots = b.input("flat_slots", (prod(shape[:-1]),), DTypeCode.INT32)
            value = b.vector_ssa(
                (VectorTermBinding("output", "indexed_move", "gather", ("cache", "slots"), shape, plane.wire_dtype),),
                ((PortName("cache"), source), (PortName("slots"), slots)),
                family=OpFamilyId("copy"), name=f"{name}_gather", capture=cap,
            )
            b.add_control_dep(value, NodeId(pid))
            nodes.extend(b.emit_logical_nodes(stage=src, requests=rctx.request_ids, layer_idx=-1))
        elements = prod(shape)
        sliced = plan.tp > 1 and not plan.sp_enabled and elements > 0 and elements % plan.tp == 0
        send, result = _emit_pp_p2p_node(
            rctx, value, direction="send", src_stage=src, dst_stage=dst, node_stage=src, micro_batch_idx=micro_batch_idx,
            prefix=prefix, spmd_plan=plan, capture=cap, explain=explain,
            transfer_shape=(1, elements // plan.tp) if sliced else shape,
            dependency=f"{name}.shard" if sliced else name,
        )
        nodes.append(send)
        if sliced:
            gather, _ = _emit_pp_tp_gather_node(
                rctx, result, full_shape=shape, dst_stage=dst, spmd_plan=plan, capture=cap, publication_id=f"{prefix}.{name}",
            )
            nodes.append(gather)

    nodes.extend(_auxiliary_transfers(rctx, plan, src, dst, micro_batch_idx, cap, explain))
    rows = rctx.active_tokens
    for owner in boundary.topk:
        transfer(owner, "topk_transfer", "prepare_indexer_indices", "output", DTypeCode.INT32, (rows, layers[owner].index_topk))
        transfer(owner, "topk_lengths_transfer", "prepare_indexer_indices", "candidate_lengths", DTypeCode.INT32, (rows, 1))
    for owner in boundary.candidates:
        transfer(owner, "candidates_transfer", "indexer", "candidate_block_indices", DTypeCode.INT32,
                 (rows, 1, layers[owner].candidate_topk_blocks))
        transfer(owner, "candidate_lengths_transfer", "indexer", "candidate_block_length", DTypeCode.INT32, (rows, 1))
    # PP forwards full update buffers with slot masks, never the whole resident page pool.
    leading = (rows, plan.pcp) if plan.pcp > 1 else (rows,)
    for owner in boundary.caches:
        for plane in shared_cache_planes(rctx, owner):
            transfer(owner, f"{plane.name}_{owner}_transfer", plane.source, plane.port, plane.dtype,
                     (*leading, plane.width), plane)
    return tuple(nodes)


def emit_pp_boundary(
    ctx: SpmdContext, x: TensorValue, *, stage_role: PpStageRole, prefix: str,
    src_stage: int | None = None, dst_stage: int | None = None, micro_batch_idx: int = 0,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit Pipeline Parallel ``Send``/``Recv`` P2P boundary ops paired by micro-batch."""
    rctx, _, ctx_stage, spmd_plan = _unpack_context(ctx, -1, plan)
    pp = spmd_plan.pp
    if pp <= 1 or stage_role == StageRole.SINGLE.value:
        return (), x
    if micro_batch_idx < 0:
        raise ModelingError(f"spmd_pp_invalid_micro_batch_idx:{micro_batch_idx}")
    cap = build_capture_declaration(rctx.step, x.layout.shape[0], -1)
    if stage_role in {StageRole.SEND, StageRole.FIRST}:
        s0 = 0 if stage_role == StageRole.FIRST.value else (ctx_stage if src_stage is None else src_stage)
        s0, s1 = _validate_pp_pair(s0, s0 + 1 if dst_stage is None else dst_stage, pp, "send")
        node, out = _emit_pp_p2p_node(rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
        return (node,), out
    if stage_role in {StageRole.RECV, StageRole.LAST}:
        s1 = pp - 1 if stage_role == StageRole.LAST.value else (ctx_stage if dst_stage is None else dst_stage)
        s0, s1 = _validate_pp_pair(s1 - 1 if src_stage is None else src_stage, s1, pp, "recv")
        node, out = _emit_pp_p2p_node(rctx, x, direction="recv", src_stage=s0, dst_stage=s1, node_stage=s1, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
        return (node,), out
    if plan is None:
        s0 = ctx_stage if src_stage is None else src_stage
        s0, s1 = _validate_pp_pair(s0, s0 + 1 if dst_stage is None else dst_stage, pp, "boundary")
        full_shape = x.layout.shape
        shared = _shared_attention_transfers(rctx, spmd_plan, s0, s1, micro_batch_idx, cap, explain)
        tp = spmd_plan.tp
        elements = prod(full_shape)
        sliced = tp > 1 and not spmd_plan.sp_enabled and elements > 0 and elements % tp == 0
        if sliced:
            send_shape = (
                (full_shape[0], full_shape[1] // tp)
                if len(full_shape) == 2 and full_shape[1] % tp == 0
                else (1, elements // tp)
            )
            send_node, mid = _emit_pp_p2p_node(
                rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0,
                micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan,
                capture=cap, explain=explain, transfer_shape=send_shape,
            )
            gather_node, out = _emit_pp_tp_gather_node(
                rctx, mid, full_shape=full_shape, dst_stage=s1, spmd_plan=spmd_plan, capture=cap,
            )
            return (send_node, gather_node, *shared), out
        send_node, out = _emit_pp_p2p_node(
            rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0,
            micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan,
            capture=cap, explain=explain,
        )
        return (send_node, *shared), out
    s0 = ctx_stage if src_stage is None else src_stage
    s0, s1 = _validate_pp_pair(s0, s0 + 1 if dst_stage is None else dst_stage, pp, "boundary")
    send_node, mid = _emit_pp_p2p_node(rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
    recv_node, out = _emit_pp_p2p_node(rctx, mid, direction="recv", src_stage=s0, dst_stage=s1, node_stage=s1, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
    return (send_node, recv_node), out


__all__ = [
    "CP_DECODE_COMM_STREAM", "CP_WEIGHT_STREAM", "CollectiveOpKind", "ContextParallelPlan",
    "DcpIndexerMergeKind", "DcpOutputExchangeKind", "DcpQueryExchangeMode",
    "DpEpTransitionPlan", "EpTransportKind", "IrHcclExpansionMode",
    "PpBoundaryPlan", "PpMicroBatchSlot", "PpStageBoundaryPair", "PpStageRole",
    "ScopedBoundaryDirection", "ScopedTpDomainPlan", "SpmdContext", "SpmdPlan", "TpCommMode",
    "emit_dcp_output_exchange_and_lse_merge", "emit_dcp_query_exchange", "emit_dcp_sharded_indexer_comm",
    "emit_deferred_residual_shard", "emit_dp_to_ep_dispatch", "emit_ep_to_dp_combine", "emit_pcp_hidden_gather_restore",
    "emit_moe_tp_gather", "emit_moe_tp_shard",
    "emit_pcp_kv_allgather", "emit_pcp_o_proj_weight_allgather", "emit_pp_boundary", "emit_draft_proposal_return",
    "emit_scoped_tp_boundary", "emit_spmd_close_sp", "emit_spmd_entry_scatter",
    "emit_spmd_post_attn", "emit_spmd_post_ffn", "emit_spmd_pre_attn", "emit_spmd_pre_ffn",
    "is_fast_sfa_dcp_exchange", "map_hccl_expansion_mode", "pcp_uniform_peer_rows",
    "plan_context_parallel", "plan_spmd_sharding",
    "sharded_candidate_allgather_tiles", "sharded_fused_sort_eligible", "sharded_indexer_tile_rows",
]
