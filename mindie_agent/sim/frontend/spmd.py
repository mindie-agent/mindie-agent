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

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from typing import Literal, TypeAlias

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import CommunicatorId, NodeId, PortName
from mindie_agent.sim.ir.comm_group_algebra import (
    RankLatticeSpec,
    validate_fine_grained_tp_groups,
)
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.feature_plan import ForceEplbMode
from mindie_agent.sim.ir.logical_graph import ExplicitPaddingPlan, LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpShardingContract,
    PhysicalCaptureDeclaration,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalOpAttributes,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.tensor_geometry import derive_divisible_padding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.infer import bit_affine_index_map
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set
from mindie_agent.sim.spec.types import HcclExpansionMode

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    tensor_bytes,
)
from .spmd_cp import (
    CP_DECODE_COMM_STREAM,
    CP_WEIGHT_STREAM,
    CollectiveOpKind,
    ContextParallelPlan,
    DcpIndexerMergeKind,
    DcpOutputExchangeKind,
    DcpQueryExchangeMode,
    IrHcclExpansionMode,
    attach_collective_contract,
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
TpCommMode: TypeAlias = Literal["none", "allreduce", "flashcomm1_sp"]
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
    alias = _SCOPE_ALIASES.get(key)
    return alias if alias is not None else key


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
    for name, value in reversed(step.scenario.model_spec.catalog_facts):
        if name == "normalization" and isinstance(value, Mapping):
            return (
                bool(value.get("norm_weight_offset")) or plan_unit_offset,
                bool(value.get("standalone_gemma_rmsnorm")),
            )
    return plan_unit_offset, False


def _is_moe_only_sp_model(step: ResolvedStep, *, has_unit_offset: bool) -> bool:
    """True for pure standard-GQA MoE models whose SP is scoped to MoE only."""
    plans = step.scenario.model_spec.layer_plans
    return (
        step.scenario.model_traits.is_moe
        and {p.attention for p in plans} == {"gqa"}
        and not has_unit_offset
        and not any(p.q_output_gate or p.indexer for p in plans)
    )


def _resolve_sp_and_tp_mode(step: ResolvedStep) -> tuple[bool, bool, TpCommMode]:
    """Resolve ``(sp_enabled, flashcomm1_enabled, tp_comm_mode)`` aligned with W_REF."""
    scen = step.scenario
    par, mc, traits, spec = scen.parallel, scen.moe_comm, scen.model_traits, scen.spec
    if par.tp <= 1:
        return False, False, "none"
    plans = scen.model_spec.layer_plans
    has_unit_offset, standalone_gemma = _normalization_facts(step)
    raw_sp, raw_fc1 = spec.parallel.sp, spec.opt.flashcomm1
    sp_set, fc1_set = is_set(raw_sp), is_set(raw_fc1)
    allows_opt = scen.stack_profile.allows_optional_fusions
    is_eager_track = is_set(spec.opt.feature_track) and str(spec.opt.feature_track).strip().lower() == "eager"
    stack_opt = allows_opt and scen.stack_profile.stack_id != "ideal_target" and not is_eager_track

    if traits.is_moe:
        kda_hc = any(p.attention == "kda" and (p.hc_mult > 1 or p.hyper_connections) for p in plans)
        mesh_ok = par.ep >= par.tp and par.ep % par.tp == 0 and (par.pp == 1 or not kda_hc)
        if not mesh_ok:
            return False, False, "allreduce"
        arch_sp = not allows_opt and par.pcp > 1 and any(p.attention == "kda" for p in plans)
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
            kda_ar = any(p.residual_block_size > 0 and p.attention == "kda" for p in plans)
            if standalone_gemma or (kda_ar and (not sp_set or not traits.has_dsa_indexer)):
                requested = True
        if not requested:
            # Without full-layer FlashComm1 SP (sp=False, flashcomm1=False), vllm-ascend
            # MoE with ep >= tp > 1 still shards tokens across TP for EP dispatch and
            # AllGathers back after combine (moe_only_sp), keeping attention on TP AR.
            moe_tp_sp = stack_opt and par.ep >= par.tp and par.pp == 1
            return False, moe_tp_sp, "allreduce"
        if _is_moe_only_sp_model(step, has_unit_offset=has_unit_offset):
            return False, mc.flashcomm1_enabled or requested, "allreduce"
        return True, mc.flashcomm1_enabled or requested, "flashcomm1_sp"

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
            active = stack_opt and step.phase == "prefill"
        if active:
            return True, mc.flashcomm1_enabled or active, "flashcomm1_sp"
        return False, False, "allreduce"

    # Non-GDN dense models stay on TP AllReduce in driver; retain sp_enabled only for
    # explicit counterfactual ParallelSpec(sp=True) boundary probes without flashcomm1.
    cf_sp = sp_set and bool(raw_sp) and not fc1_set and scen.admission_tier == "counterfactual_hypothesis"
    return cf_sp, False, "allreduce"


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
    first_moe = next((i for i, lp in enumerate(plans) if lp.ffn == "moe" or lp.num_experts > 0), 0)
    if first_moe <= 0:
        return 0
    _, standalone_gemma = _normalization_facts(step)
    if not (all(lp.attention == "mla" for lp in plans) or standalone_gemma):
        return 0
    if not all(lp.ffn != "moe" and lp.num_experts == 0 for lp in plans[:first_moe]):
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
            "mc2" if (mc.effective_fused_mc2 > 0 or mc.moe_comm_mode == "mc2")
            else ("allgather" if mc.moe_comm_mode == "allgather" else "alltoall")
        )
    elif traits.is_moe and par.dp > 1 and mc.moe_comm_mode == "allgather":
        ep_transport = "allgather"
    else:
        ep_transport = "none"

    dp_ep = DpEpTransitionPlan(
        par.dp, par.ep, par.etp, ep_transport, mc.effective_fused_mc2, mc.hccl_op_expansion_mode,
        par.shared_expert_dp, mc.force_eplb_mode, ep_transport == "allgather",
        ep_transport in {"alltoall", "mc2"}, lattice.ep_groups(), lattice.dp_groups(),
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


_attach_hccl_contract = attach_collective_contract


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
    preserve_narrow_alias: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit SP/FlashComm1 AllGather or ReduceScatter with Wave 0 ``ExplicitPaddingPlan``."""
    builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
    tp_axis = Slot.of(AxisName("tp"))
    if kind == "allgather":
        pad_plan = derive_divisible_padding(valid_tokens, tp, axis=0)
        local_rows, padded_rows = x.layout.shape[0], x.layout.shape[0] * tp
        if padded_rows != pad_plan.padded_extent:
            eff_valid = min(valid_tokens, padded_rows)
            pad_plan = ExplicitPaddingPlan(
                0, eff_valid, padded_rows, max(0, padded_rows - eff_valid),
                alignment=tp, local_padded_extent=Slot.of(local_rows),
            )
        out = builder.collective(
            x, kind="allgather", axis="tp", group_size=tp, dim=0,
            ordered_group_ranks=group_ranks, padding_plan=Slot.of(pad_plan), name=name, capture=capture,
        )
        sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp), gathered=Slot.of(True))
        phys_in, phys_out = (local_rows, *x.layout.shape[1:]), (padded_rows, *x.layout.shape[1:])
        out_val = (
            builder.narrow(out, axis=0, start=0, length=pad_plan.valid_extent)
            if pad_plan.has_padding and preserve_narrow_alias
            else (
                TensorValue(
                    out.producer, out.dtype,
                    TensorLayout.contiguous((pad_plan.valid_extent, *out.layout.shape[1:])),
                    out.output, layout_kind="ND",
                )
                if pad_plan.has_padding else out
            )
        )
    else:
        pad_plan = derive_divisible_padding(x.layout.shape[0], tp, axis=0)
        out_val = builder.collective(
            x, kind="reduce_scatter", axis="tp", group_size=tp, dim=0, ordered_group_ranks=group_ranks,
            pad_policy="explicit_pad", padding_plan=Slot.of(pad_plan), name=name, capture=capture,
        )
        sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp), reduce_scattered=Slot.of(True))
        phys_in = (pad_plan.padded_extent, *x.layout.shape[1:])
        phys_out = (pad_plan.local_padded_extent.value, *x.layout.shape[1:])
    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    sharding = OpShardingContract(
        group_axis=tp_axis, comm_axis=tp_axis, collective=Slot.of(kind),
        comm_group_size=Slot.of(tp), tp=Slot.of(tp), sp=Slot.of(True),
        group_ranks=group_ranks, sequence_parallel=Slot.of(sp_decl),
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=expansion_mode, collective_op=kind,
        ordered_ranks=group_ranks, source_tag=f"spmd.flashcomm1_{kind}",
        physical_in_shape=Slot.of(phys_in), physical_out_shape=Slot.of(phys_out),
    )
    if kind == "allgather" and x.producer.endswith(".ffn_residual_add") and x.layout.elements > 0:
        in_real = AffinePortRealization(
            port_name="x",
            source=Slot.of(bit_affine_index_map(TensorLayout.contiguous(phys_in), x.dtype)),
            required_dtype=x.dtype,
            required_align_bits=8,
            accepts_strided=False,
            intent="auto",
            operand_port=str(x.output) if str(x.output) != "x" else "",
        )
        node = replace(node, ports=replace(node.ports, affine_realizations=(in_real,)))
    _record_explain(
        explain, "policy:parallel", node.op_id,
        f"L{layer_idx} SP/FlashComm1 {kind} (tp={tp}, pad_after={pad_plan.pad_after})",
        f"emits_sp_{kind}", (("tp", str(tp)), ("valid_tokens", str(pad_plan.valid_extent))),
    )
    if kind == "allgather" and unpad_view and pad_plan.has_padding:
        vb = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        ag_tv = TensorValue(
            producer=node.op_id, dtype=x.dtype,
            layout=TensorLayout.contiguous(phys_out), output=str(out_val.output), layout_kind="ND",
        )
        viewed = vb.materialize_view(
            vb.narrow(ag_tv, axis=0, start=0, length=pad_plan.valid_extent),
            name=f"{name}_view",
        )
        view_nodes = vb.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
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
    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(group_axis_name)), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of("allreduce"), comm_group_size=Slot.of(group_size), tp=Slot.of(group_size),
        group_ranks=group_ranks, local_tp_width=local_tp_width, local_tp_stride=local_tp_stride,
        local_tp_applied=Slot.of(True) if group_axis_name == "local_tp" else EMPTY_SLOT,
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=expansion_mode, collective_op="allreduce",
        ordered_ranks=group_ranks, source_tag=f"spmd.{group_axis_name}_allreduce",
    )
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
    if direction == "enter":
        if dom.entry_collective != "allgather":
            return (), x
        builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        out = builder.collective(
            x, kind="allgather", axis="tp", group_size=dom.width, dim=0,
            ordered_group_ranks=ranks, name=f"{canon}_local_tp_allgather", capture=cap_decl,
        )
        (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
        coll_op: CollectiveOpKind = "allgather"
        phys_in: Slot[tuple[int, ...]] = EMPTY_SLOT
        phys_out: Slot[tuple[int, ...]] = EMPTY_SLOT
        rel = "emits_scoped_tp_gather"
    elif dom.exit_collective == "reduce_scatter":
        pad_plan = derive_divisible_padding(x.layout.shape[0], dom.width, axis=0)
        builder = _make_builder(rctx, prefix=prefix, layer_idx=layer_idx, stage=stage)
        out = builder.collective(
            x, kind="reduce_scatter", axis="tp", group_size=dom.width, dim=0, ordered_group_ranks=ranks,
            pad_policy="explicit_pad", padding_plan=Slot.of(pad_plan),
            name=f"{canon}_local_tp_reduce_scatter", capture=cap_decl,
        )
        (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
        coll_op = "reduce_scatter"
        phys_in = Slot.of((pad_plan.padded_extent, *x.layout.shape[1:]))
        phys_out = Slot.of((pad_plan.local_padded_extent.value, *x.layout.shape[1:]))
        rel = "emits_scoped_tp_reduce_scatter"
    else:
        return _emit_tp_allreduce(
            rctx, x, axis="tp", group_axis_name=dom.axis, group_size=dom.width, layer_idx=layer_idx,
            stage=stage, prefix=prefix, name=f"{canon}_scoped_tp_allreduce",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=ranks,
            local_tp_width=Slot.of(dom.width) if dom.axis == "local_tp" else EMPTY_SLOT,
            local_tp_stride=Slot.of(dom.stride) if dom.axis == "local_tp" else EMPTY_SLOT,
            capture=cap_decl, explain=explain,
        )
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of(coll_op), comm_group_size=Slot.of(dom.width),
        local_tp_width=Slot.of(dom.width), local_tp_stride=Slot.of(dom.stride),
        local_tp_applied=Slot.of(True), group_ranks=ranks,
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=spmd_plan.hccl_op_expansion_mode,
        collective_op=coll_op, ordered_ranks=ranks, source_tag=f"spmd.scoped_tp.{canon}.{direction}",
        physical_in_shape=phys_in, physical_out_shape=phys_out,
    )
    _record_explain(explain, "policy:parallel", node.op_id, f"L{layer_idx} scoped_tp({canon}) {coll_op}", rel, (("width", str(dom.width)),))
    return (node,), out


def emit_spmd_entry_scatter(
    ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None,
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Locally shard stage-entry hidden rows into SP/FlashComm1 (zero HCCL)."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, -1, plan)
    if not spmd_plan.sp_enabled or spmd_plan.tp <= 1 or spmd_plan.deferred_sp_layer > 0:
        return (), x
    tp = spmd_plan.tp
    pad_plan = derive_divisible_padding(x.layout.shape[0], tp, axis=0)
    local_rows = pad_plan.local_padded_extent.value
    phys_in = (pad_plan.padded_extent, *x.layout.shape[1:])
    phys_out = (local_rows, *x.layout.shape[1:])
    tp_axis = Slot.of(AxisName("tp"))
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))
    cap = build_capture_declaration(rctx.step, x.layout.shape[0], -1)
    builder = _make_builder(rctx, prefix=prefix, layer_idx=-1, stage=stage)
    out_val = builder.materialize_view(replace(x, layout=TensorLayout.contiguous(phys_out)), name="sp_entry_scatter")
    (raw_node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=-1)
    sp_decl = SequenceParallelDeclaration(True, tp_axis, Slot.of(tp))
    sharding = OpShardingContract(
        group_axis=tp_axis, comm_axis=tp_axis, comm_group_size=Slot.of(tp),
        tp=Slot.of(tp), sp=Slot.of(True), group_ranks=tp_ranks,
        sequence_parallel=Slot.of(sp_decl),
    )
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
    node = replace(
        raw_node,
        logical_inputs=(TensorSpec(str(x.output) if x.producer else "x", x.layout.shape, x.dtype, tensor_bytes(x.layout.shape, x.dtype)),),
        logical_outputs=(TensorSpec("output", phys_out, x.dtype, tensor_bytes(phys_out, x.dtype)),),
        padding_plan=Slot.of(pad_plan),
        sharding=sharding,
        capture=cap,
        ports=replace(
            raw_node.ports,
            source_layout=Slot.of(in_lay),
            output_layout=Slot.of(out_lay),
            tensor_inputs=(in_geom,),
            tensor_outputs=(out_geom,),
        ),
    )
    _record_explain(
        explain, "policy:parallel", node.op_id,
        f"Stage-entry local SP shard (tp={tp}, pad_after={pad_plan.pad_after})",
        "emits_sp_entry_shard", (("tp", str(tp)), ("valid_tokens", str(pad_plan.valid_extent))),
    )
    return (node,), out_val


def emit_spmd_close_sp(
    ctx: SpmdContext, x: TensorValue, *, prefix: str, plan: SpmdPlan | None = None,
    explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Close SP/FlashComm1 sharded stream via final AllGather before ``lm_head``."""
    rctx, _, stage, spmd_plan = _unpack_context(ctx, -1, plan)
    if not spmd_plan.sp_enabled or spmd_plan.tp <= 1:
        return (), x
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))
    return _emit_sp_collective(
        rctx, x, kind="allgather", valid_tokens=rctx.active_tokens, tp=spmd_plan.tp, layer_idx=-1,
        stage=stage, prefix=prefix, name="sp_close_allgather",
        expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
        capture=build_capture_declaration(rctx.step, rctx.active_tokens, -1), explain=explain,
        unpad_view=True,
    )


def _emit_dp_ep_transition(
    ctx: SpmdContext, x: TensorValue, *, comm_stage: Literal["dispatch", "combine"],
    layer_idx: int, prefix: str, local_rows: int | None = None,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    dp_ep = spmd_plan.dp_ep
    if dp_ep.ep_transport == "none":
        return (), x
    if layer_plan is not None and layer_plan.ffn != "moe" and layer_plan.num_experts <= 0:
        return (), x

    owner_rank = spmd_plan.lattice.stage_rank(rctx.replica, stage, 0)
    ep_ranks = _group_containing(dp_ep.ep_groups, owner_rank)
    dp_ranks = _group_containing(dp_ep.dp_groups, owner_rank)
    top_k = (layer_plan.top_k if layer_plan is not None and layer_plan.top_k > 0 else rctx.model.top_k) or 1
    num_experts = (layer_plan.num_experts if layer_plan is not None and layer_plan.num_experts > 0 else rctx.model.num_experts) or dp_ep.ep
    is_dispatch = comm_stage == "dispatch"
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

    if dp_ep.ep_transport == "allgather":
        axis: MeshAxisName = "dp" if dp_ep.dp > 1 and dp_ep.ep <= 1 else "ep"
        width, ranks = (dp_ep.dp, dp_ranks) if axis == "dp" else (dp_ep.ep, ep_ranks)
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
    elif dp_ep.ep_transport == "alltoall":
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

    (node,) = builder.emit_logical_nodes(stage=stage, requests=rctx.request_ids, layer_idx=layer_idx)
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)), collective=Slot.of(coll_kind),
        comm_group_size=Slot.of(width), dp=Slot.of(dp_ep.dp), ep=Slot.of(dp_ep.ep),
        ep_transport_mode=Slot.of(True), group_ranks=ranks,
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=dp_ep.hccl_op_expansion_mode, collective_op=coll_kind,
        ordered_ranks=ranks, source_tag=f"spmd.dp_ep.{comm_stage}.{abi_kind}",
        physical_in_shape=phys_in, physical_out_shape=phys_out,
    )
    node = replace(
        node,
        logical_attrs=replace(
            node.logical_attrs,
            abi=Slot.of(LogicalAbiDeclaration(moe_transport_kind=Slot.of(abi_kind), comm_stage=Slot.of(comm_stage))),
            ep=Slot.of(dp_ep.ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_experts),
        ),
    )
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
        )
        nodes.extend(sp_nodes)
    else:
        scoped_nodes, cur = emit_scoped_tp_boundary(
            ctx, cur, scope="attention", direction="enter", layer_idx=layer_idx,
            prefix=prefix, plan=spmd_plan, explain=explain,
        )
        nodes.extend(scoped_nodes)

    cp_nodes, cur = emit_cp_pre_attn(
        rctx, cur, cp_plan=spmd_plan.cp_plan, layer_plan=layer_plan, tp=spmd_plan.tp,
        layer_idx=layer_idx, prefix=prefix, stage=stage, capture=cap_decl, explain=explain,
    )
    nodes.extend(cp_nodes)
    return tuple(nodes), cur


def emit_spmd_post_attn(
    ctx: SpmdContext, x: TensorValue, *, layer_idx: int, prefix: str,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit post-attention SPMD obligations (DCP LSE merge, scoped_tp, SP ReduceScatter, or TP AllReduce)."""
    rctx, layer_plan, stage, spmd_plan = _unpack_context(ctx, layer_idx, plan)
    nodes: list[LogicalOpNode] = []
    cur = x
    cap_decl = build_capture_declaration(rctx.step, x.layout.shape[0], layer_idx)
    tp_ranks = _group_containing(spmd_plan.dp_ep.tp_groups, spmd_plan.lattice.stage_rank(rctx.replica, stage, 0))

    is_kv_attn = layer_plan is None or layer_plan.attention in {"mla", "gqa"}
    if spmd_plan.cp_plan.dcp_active and is_kv_attn and len(cur.layout.shape) >= 2:
        dcp_nodes, cur = emit_dcp_output_exchange_and_lse_merge(
            cur, cp_plan=spmd_plan.cp_plan, local_heads=rctx.scenario.parallel.local_query_heads,
            layer_idx=layer_idx, prefix=prefix, stage=stage, role=rctx.role, requests=rctx.request_ids,
            replica=rctx.replica, capture_intent=rctx.capture_intent, capture=cap_decl, explain=explain,
        )
        nodes.extend(dcp_nodes)

    if spmd_plan.scoped_domain("attention").present:
        scoped_nodes, cur = emit_scoped_tp_boundary(
            ctx, cur, scope="attention", direction="exit", layer_idx=layer_idx,
            prefix=prefix, plan=spmd_plan, explain=explain,
        )
        nodes.extend(scoped_nodes)
        return tuple(nodes), cur

    deferred_dense = spmd_plan.deferred_sp_layer > 0 and 0 <= layer_idx < spmd_plan.deferred_sp_layer
    if spmd_plan.tp_comm_mode == "flashcomm1_sp" and not deferred_dense:
        rs_nodes, cur = _emit_sp_collective(
            rctx, cur, kind="reduce_scatter", valid_tokens=cur.layout.shape[0], tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_post_attn_reduce_scatter",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
        nodes.extend(rs_nodes)
    elif spmd_plan.tp_comm_mode == "allreduce" or (spmd_plan.tp_comm_mode == "flashcomm1_sp" and deferred_dense):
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
    is_moe_layer = layer_plan is not None and (layer_plan.ffn == "moe" or layer_plan.num_experts > 0)
    if is_moe_layer and spmd_plan.dp_ep.ep_transport != "none":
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
            unpad_view=True,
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
    is_moe_layer = layer_plan is not None and (layer_plan.ffn == "moe" or layer_plan.num_experts > 0)

    if is_moe_layer and spmd_plan.dp_ep.ep_transport != "none":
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
    if spmd_plan.tp_comm_mode == "flashcomm1_sp" and not deferred_dense:
        return _emit_sp_collective(
            rctx, x, kind="reduce_scatter", valid_tokens=x.layout.shape[0], tp=spmd_plan.tp,
            layer_idx=layer_idx, stage=stage, prefix=prefix, name="sp_post_ffn_reduce_scatter",
            expansion_mode=spmd_plan.hccl_op_expansion_mode, group_ranks=tp_ranks,
            capture=cap_decl, explain=explain,
        )
    if spmd_plan.tp_comm_mode == "allreduce" or (spmd_plan.tp_comm_mode == "flashcomm1_sp" and deferred_dense):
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
) -> tuple[LogicalOpNode, TensorValue]:
    peer_ranks = (
        spmd_plan.lattice.stage_rank(rctx.replica, src_stage, 0),
        spmd_plan.lattice.stage_rank(rctx.replica, dst_stage, 0),
    )
    pair_id = f"pp:mb{micro_batch_idx}:s{src_stage}_to_s{dst_stage}"
    comm_id = CommunicatorId(pair_id)
    stem = f"pp_{direction}_mb{micro_batch_idx}_s{src_stage}_to_s{dst_stage}"
    op_id = f"{prefix}.{stem}" if prefix else stem
    shape = x.layout.shape if transfer_shape is None else transfer_shape
    nbytes = tensor_bytes(shape, x.dtype)
    pp_axis = Slot.of(AxisName("pp"))
    sharding = OpShardingContract(
        group_axis=pp_axis, comm_axis=pp_axis, collective=Slot.of(direction), collective_id=Slot.of(comm_id),
        reverse_of_collective=Slot.of(comm_id) if direction == "recv" else EMPTY_SLOT,
        comm_group_size=Slot.of(2), source_stage=Slot.of(src_stage),
        destination_stage=Slot.of(dst_stage), group_ranks=peer_ranks,
        wire_bytes=Slot.of(float(nbytes)),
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
        sharding=sharding, stage=node_stage, requests=rctx.request_ids,
        capture=capture, capture_intent=Slot.of(rctx.capture_intent),
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=spmd_plan.hccl_op_expansion_mode,
        collective_op=direction, ordered_ranks=peer_ranks, source_tag=f"spmd.pp_{direction}",
        call_id=Slot.of(pair_id), communicator_id=Slot.of(comm_id),
    )
    _record_explain(
        explain, "policy:parallel", op_id,
        f"PP {direction} mb={micro_batch_idx} s{src_stage}->s{dst_stage}",
        f"emits_pp_{direction}", (("src_stage", str(src_stage)), ("dst_stage", str(dst_stage))),
    )
    return node, TensorValue(op_id, x.dtype, TensorLayout.contiguous(shape), "output", layout_kind="ND")


def _parse_pp_prefix_stages(prefix: str) -> tuple[int, int] | None:
    if "_to_" not in prefix:
        return None
    left, right = prefix.rsplit("_to_", 1)
    left_tok = left.rsplit(".", 1)[-1]
    if not (left_tok.startswith("s") and right.startswith("s")):
        return None
    s0_txt, s1_txt = left_tok[1:], right[1:]
    if not (s0_txt.isdigit() and s1_txt.isdigit()):
        return None
    return int(s0_txt), int(s1_txt)


def _emit_pp_tp_gather_node(
    rctx: ReplicaBuildContext, mid: TensorValue, *, full_shape: tuple[int, ...],
    dst_stage: int, spmd_plan: SpmdPlan, capture: Slot[PhysicalCaptureDeclaration],
) -> tuple[LogicalOpNode, TensorValue]:
    tp = spmd_plan.tp
    op_id = f"{mid.producer}.tp_gather"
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
        sharding=sharding, stage=dst_stage, requests=rctx.request_ids,
        capture=capture, capture_intent=Slot.of(rctx.capture_intent),
    )
    node = _attach_hccl_contract(
        node, sharding=sharding, expansion_mode=spmd_plan.hccl_op_expansion_mode,
        collective_op="allgather", ordered_ranks=tp_ranks, source_tag="spmd.pp_tp_gather",
    )
    return node, TensorValue(op_id, mid.dtype, TensorLayout.contiguous(full_shape), "output", layout_kind="ND")


def _validate_pp_pair(src: int, dst: int, pp: int, tag: str) -> tuple[int, int]:
    if not (0 <= src < dst < pp):
        raise ModelingError(f"spmd_pp_invalid_{tag}_stages:src={src}:dst={dst}:pp={pp}")
    return src, dst


def emit_pp_boundary(
    ctx: SpmdContext, x: TensorValue, *, stage_role: PpStageRole, prefix: str,
    src_stage: int | None = None, dst_stage: int | None = None, micro_batch_idx: int = 0,
    plan: SpmdPlan | None = None, explain: ExplainAccumulator | None = None,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit Pipeline Parallel ``Send``/``Recv`` P2P boundary ops paired by micro-batch."""
    rctx, _, ctx_stage, spmd_plan = _unpack_context(ctx, -1, plan)
    pp = spmd_plan.pp
    if pp <= 1 or stage_role == "single":
        return (), x
    if micro_batch_idx < 0:
        raise ModelingError(f"spmd_pp_invalid_micro_batch_idx:{micro_batch_idx}")
    cap = build_capture_declaration(rctx.step, x.layout.shape[0], -1)
    if stage_role in {"send", "first"}:
        s0 = 0 if stage_role == "first" else (ctx_stage if src_stage is None else src_stage)
        s0, s1 = _validate_pp_pair(s0, s0 + 1 if dst_stage is None else dst_stage, pp, "send")
        node, out = _emit_pp_p2p_node(rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
        return (node,), out
    if stage_role in {"recv", "last"}:
        s1 = pp - 1 if stage_role == "last" else (ctx_stage if dst_stage is None else dst_stage)
        s0, s1 = _validate_pp_pair(s1 - 1 if src_stage is None else src_stage, s1, pp, "recv")
        node, out = _emit_pp_p2p_node(rctx, x, direction="recv", src_stage=s0, dst_stage=s1, node_stage=s1, micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan, capture=cap, explain=explain)
        return (node,), out
    if src_stage is None and dst_stage is None and plan is None:
        parsed = _parse_pp_prefix_stages(prefix)
        s0, s1 = _validate_pp_pair(
            parsed[0] if parsed is not None else ctx_stage,
            parsed[1] if parsed is not None else ctx_stage + 1,
            pp, "boundary",
        )
        full_shape = x.layout.shape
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
            return (send_node, gather_node), out
        send_node, out = _emit_pp_p2p_node(
            rctx, x, direction="send", src_stage=s0, dst_stage=s1, node_stage=s0,
            micro_batch_idx=micro_batch_idx, prefix=prefix, spmd_plan=spmd_plan,
            capture=cap, explain=explain,
        )
        return (send_node,), out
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
    "emit_dp_to_ep_dispatch", "emit_ep_to_dp_combine", "emit_pcp_hidden_gather_restore",
    "emit_pcp_kv_allgather", "emit_pcp_o_proj_weight_allgather", "emit_pp_boundary",
    "emit_scoped_tp_boundary", "emit_spmd_close_sp", "emit_spmd_entry_scatter",
    "emit_spmd_post_attn", "emit_spmd_post_ffn", "emit_spmd_pre_attn", "emit_spmd_pre_ffn",
    "is_fast_sfa_dcp_exchange", "map_hccl_expansion_mode", "pcp_uniform_peer_rows",
    "plan_context_parallel", "plan_spmd_sharding",
    "sharded_candidate_allgather_tiles", "sharded_fused_sort_eligible", "sharded_indexer_tile_rows",
]
