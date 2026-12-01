# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public entrypoint for the governed hyper-connections operator family.

[Role] Register recipe ownership and resolve the physical ISA strategy.
[Invariants] Dispatch uses explicit datapath identity and preserves the caller's
  occurrence, tensor contract, and verified source provenance.
[Timeouts & Locks] Pure bounded lookup and planning. No locks.
[Side-Effect Policy] Import and planning do not register global state or use
  device runtimes.
"""
from __future__ import annotations

from mindie_agent.sim.schema.operators import OpSpec

from ...mechanism import Geometry, OperatorPlan, PlannedRecipe
from ...results import FusedPipelineDescriptor, OpOccurrence
from ..contracts import OperatorFamilySpec, OperatorPlanningContext, ResolvedOperator
from .arch22 import STRATEGY as MEMBASE_STRATEGY
from .arch35 import STRATEGY as REGBASE_STRATEGY
from .common import (
    ATTNRES_CALLER_SOURCES,
    FAMILY,
    OWNED_RECIPES,
    AttnResContract,
    EngramGateContract,
    MhcContract,
    TextGatedGuardDecision,
    TextGatedResidualContract,
    attnres_max_resident_rows,
    build_governed_bindings,
    evaluate_text_gated_guard,
    gap,
    recipe_kind,
    sinkhorn_vector_ops,
)
from .leaf import HYPER_CONNECTIONS_DESCRIPTOR

_STRATEGIES = {
    strategy.arch_id: strategy for strategy in (MEMBASE_STRATEGY, REGBASE_STRATEGY)
}


def resolve_operator_plan(op: OpSpec, ctx: OperatorPlanningContext) -> ResolvedOperator:
    """Resolve one occurrence against an explicitly declared device datapath."""
    if op.family == "attn_res_prefix" and "attn_res_view" in dict(op.metadata):
        from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import (
            IMPLEMENTATION as PREFIX_IMPL,
        )
        from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import (
            build as build_prefix,
        )

        plan = build_prefix(op, ctx.geometry)
        p_meta = dict(plan.metadata)
        return ResolvedOperator(
            ctx.occurrence, op, plan, PREFIX_IMPL, ATTNRES_CALLER_SOURCES, None,
            precision_abi=p_meta.get("precision_abi"),
            kernel_binding=p_meta.get("kernel_binding"),
            owner_schedule=p_meta.get("owner_schedule"),
        )
    arch_id = ctx.compute_arch.arch_id
    strategy = _STRATEGIES.get(arch_id)
    if strategy is None:
        raise gap("hyper_connections_arch_unsupported", str(arch_id))
    plan = strategy.build(op, ctx)
    spec = plan.pipeline_spec
    descriptor = FusedPipelineDescriptor(
        owner=ctx.occurrence,
        family=spec.family,
        implementation=spec.implementation,
        member_op_ids=(op.op_id,),
        absorbed_source_op_ids=(),
        phases=spec.phases,
        sources=spec.sources,
        repeats=spec.repeats,
    )
    precision_abi, kernel_binding, owner_schedule = build_governed_bindings(
        op, ctx, plan, recipe_kind(op), spec.sources,
    )
    return ResolvedOperator(
        ctx.occurrence, op, plan, spec.implementation, spec.sources, descriptor,
        precision_abi=precision_abi,
        kernel_binding=kernel_binding,
        owner_schedule=owner_schedule,
    )


def build(op: OpSpec, geometry: Geometry) -> OperatorPlan:
    """Build a plan through the same resolver used by the family registry."""
    if op.family == "attn_res_prefix" and "attn_res_view" in dict(op.metadata):
        from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import (
            build as build_prefix,
        )

        return build_prefix(op, geometry)
    if geometry.datapath is None:
        raise gap("hyper_connections_requires_datapath", op.op_id)
    context = OperatorPlanningContext(
        OpOccurrence(geometry.replica, op.stage, geometry.rank, op.op_id),
        geometry,
        geometry.datapath,
        requested_abi=dict(op.metadata).get("requested_abi"),
        stream_owners=geometry.stream_owners,
    )
    return resolve_operator_plan(op, context).recipe


class GovernedAttnResRecipe(PlannedRecipe):
    """Preserve AttnRes prefix view preparation while keeping governed ownership."""

    def prepare(self, op: OpSpec, geometry: Geometry):
        if op.family == "attn_res_prefix" and "attn_res_view" in dict(op.metadata):
            from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import (
                AttnResRecipe,
            )
            from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import (
                build as build_prefix,
            )

            return AttnResRecipe(build_prefix).prepare(op, geometry)
        return super().prepare(op, geometry)


def register_family() -> OperatorFamilySpec:
    """Return the single ownership declaration for these operator recipes."""
    return OperatorFamilySpec(
        name=FAMILY,
        families=frozenset({"mhc", "attention_residual", "engram_gate", FAMILY}),
        owned_recipe_ids=OWNED_RECIPES,
        resolve=resolve_operator_plan,
        delegated_legacy_recipe_ids=frozenset({
            "hc_inverse_rms",
            "hc_normalize_scale_bias_gate",
            "hc_sinkhorn",
            "hc_pre_mix",
            "hc_post_mix",
        }),
    )


__all__ = [
    "AttnResContract",
    "HYPER_CONNECTIONS_DESCRIPTOR",
    "EngramGateContract",
    "MhcContract",
    "TextGatedGuardDecision",
    "TextGatedResidualContract",
    "attnres_max_resident_rows",
    "build",
    "evaluate_text_gated_guard",
    "register_family",
    "resolve_operator_plan",
    "sinkhorn_vector_ops",
]
