# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single public entrypoint and dispatcher for the governed ``rotary`` family.

[Role] Register the ``rotary`` operator family in ``FamilyRegistry`` and
  resolve rotary ``OpSpec`` occurrences against explicit ``DatapathCapabilitySpec``
  and ABI declarations.
[Invariants] Unified rotate-half formulation shared across ``npu_arch_2201`` and
  ``npu_arch_3510``; validates declared ``gm->ub`` and ``ub->gm`` routes when
  datapath paths are present and rejects unsupported explicit ABI requests.
[Timeouts & Locks] O(1) capability checks and plan resolution; no I/O or locks.
[Side-Effect Policy] Pure immutable ``OperatorFamilySpec`` and ``ResolvedOperator``.
"""
from __future__ import annotations

from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec

from ..contracts import (
    OperatorFamilySpec,
    OperatorPlanningContext,
    ResolvedOperator,
)
from .common import (
    IMPLEMENTATION,
    SOURCES,
    SUPPORTED_ABIS,
    TARGET_BACKEND,
    RotaryPhysics,
    build,
    describe,
)
from .family_v41_rotary import IMPLEMENTATION as PARTIAL_IMPLEMENTATION
from .family_v41_rotary import RECIPE_IDS as PARTIAL_RECIPES
from .family_v41_rotary import SOURCES as PARTIAL_SOURCES
from .family_v41_rotary import build_partial


def resolve_operator_plan(
    op: OpSpec,
    ctx: OperatorPlanningContext,
    /,
) -> ResolvedOperator:
    """Validate ABI and datapath prerequisites, then build the rotary plan."""
    partial = op.family == "rotary" and op.recipe in PARTIAL_RECIPES
    allowed_abis = {"aclnnInplacePartialRotaryMul"} if partial else SUPPORTED_ABIS
    if ctx.requested_abi is not None and ctx.requested_abi not in allowed_abis:
        raise ModelingError(f"rotary_abi_unsupported:{ctx.requested_abi}")
    if ctx.datapath.usable_paths and (
        not ctx.datapath.has_path("gm", "ub") or not ctx.datapath.has_path("ub", "gm")
    ):
        raise ModelingError(f"rotary_datapath_missing_gm_ub:{ctx.compute_arch.arch_id}")
    plan = build_partial(op, ctx.geometry) if partial else build(op, ctx)
    descriptor = describe(op, ctx, plan)
    return ResolvedOperator(
        occurrence=ctx.occurrence,
        op=op,
        recipe=plan,
        implementation=PARTIAL_IMPLEMENTATION if partial else IMPLEMENTATION,
        sources=PARTIAL_SOURCES if partial else SOURCES,
        descriptor=descriptor,
    )


def register_family() -> OperatorFamilySpec:
    """Return the single-owner ``OperatorFamilySpec`` for ``rotary``."""
    return OperatorFamilySpec(
        name="rotary",
        families=frozenset({"rotary"}),
        owned_recipe_ids=PARTIAL_RECIPES | {"rotary", "rotary_position_embedding"},
        resolve=resolve_operator_plan,
        traffic_rewrite_capable=True,
        delegated_legacy_recipe_ids=frozenset({
            "compress_rotary",
            "draft_context_k_rope",
            "draft_context_kv_rope",
            "index_compress_rotary",
            "index_query_rotary",
            "index_rotary",
            "split_qkv_rmsnorm_mrope_fused",
        }),
    )


def leaf_descriptor() -> LeafKernelDescriptor:
    """Register the typed rotary variants when the hub opts in."""
    return LeafKernelDescriptor(
        "rotary", frozenset({"vector_norm"}),
        frozenset({
            "rotary", "rotary_composite", "rotary_embedding", "rotary_embedding_composite",
            "rotary_position_embedding", "torch_npu.npu_rotary_mul", "v41_partial_rotary",
            "inplace_partial_rotary_mul", "inplace_partial_rotary_mul_composite",
        }),
        RotaryPhysics(),
        upstream_sources=tuple(source.relative_path for source in (*SOURCES, *PARTIAL_SOURCES)),
    )


ROTARY_DESCRIPTOR = leaf_descriptor()


__all__ = [
    "SOURCES",
    "TARGET_BACKEND",
    "ROTARY_DESCRIPTOR",
    "leaf_descriptor",
    "register_family",
    "resolve_operator_plan",
]
