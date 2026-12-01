# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical mechanism binding registry for the 238-pair operator census.

[Role] Resolve one operator family/recipe pair to one of the five declared
  physical mechanism classes, or to an explicit control/transfer mechanism.
[Invariants] Selection never returns an aggregate envelope. Unknown mechanisms
  raise the canonical ``unmodeled_operator_mechanism`` error. Exact source
  planners and caller recipe/family bindings are resolved before this registry
  by ``RecipeBook``.
[Timeouts & Locks] Constant-time family lookups and bounded recipe prefix
  checks; no I/O or locks.
[Side-Effect Policy] Pure immutable binding records.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from mindie_agent.sim.prediction.operators.attention.attention_pipeline import (
    TiledFlashAndPagedAttentionRecipe,
)
from mindie_agent.sim.prediction.operators.collectives.topology_collective import (
    TopologyCollectiveRecipe,
)
from mindie_agent.sim.prediction.operators.recurrent.linear_attention_pipeline import (
    ChunkedLinearAttentionRecipe,
)
from mindie_agent.sim.prediction.operators.sparse_indexer.sparse_indexer_pipeline import (
    TiledSparseIndexerRecipe,
)
from mindie_agent.sim.prediction.operators.vector.vector_pipeline import (
    AIVTiledVectorAndGatherRecipe,
)
from mindie_agent.sim.schema.common import ModelingError

from .program import KernelProgram, Stage


@dataclass(frozen=True)
class MechanismBinding:
    phase: str
    family: str
    recipe: str
    mechanism: str
    variant: str


@dataclass(frozen=True)
class ControlSyncRecipe:
    """Declared event/barrier/state-publication mechanism with no payload."""

    mechanism: str = "control_sync"

    def lower(self, context):
        # A declared host/event service is the control mechanism itself and is
        # paid exactly once.  Any *payload* resource (HBM, MTE2/3, vector,
        # Cube, link) means the family was mis-bound to a control recipe and
        # must raise instead of executing an empty program.
        declared = {**dict(context.native_work or {}), **dict(context.work or {})}
        control = {}
        payload = {}
        for name, value in declared.items():
            amount = float(value)
            if amount <= 0.0:
                continue
            key = str(name)
            if key.startswith("host") or key.startswith("scheduler@"):
                control[key] = amount
            else:
                payload[key] = amount
        if payload:
            family = str(getattr(context.op, "family", ""))
            recipe = str(getattr(context.op, "recipe", ""))
            work = sorted((name, value) for name, value in payload.items())
            raise ModelingError(
                f"unmodeled_operator_mechanism:{family}:{recipe}:"
                + ",".join(f"{name}={value:.6g}" for name, value in work))
        # A declared host resource pays the control's own event latency once.
        # A caller that declares no host resource keeps the empty program; the
        # bookkeeping then belongs to that caller's submission boundary.
        # The same host service can be published under a logical role and its
        # physical name; the control pays that service once, not per alias.
        latency = float(max(control.values())) if control else 0.0
        return KernelProgram((Stage("arrive", keep_empty=True),
                              Stage("publish", after=("arrive",), latency=latency,
                                    keep_empty=latency <= 0.0)),
                             minimum_ms=context.minimum_ms)


ATTENTION = TiledFlashAndPagedAttentionRecipe()
INDEXER = TiledSparseIndexerRecipe()
LINEAR = ChunkedLinearAttentionRecipe()
VECTOR = AIVTiledVectorAndGatherRecipe()
COLLECTIVE = TopologyCollectiveRecipe()
CONTROL = ControlSyncRecipe()

ATTENTION_FAMILIES = frozenset({
    "attention", "mla", "compressed_attention", "dcp_logsumexp_attention_update",
})
INDEXER_FAMILIES = frozenset({"index_pool", "indexer"})
INDEXER_TOPK_RECIPES = frozenset({
    "index_pool_topk", "index_topk", "index_pool_compress",
    "index_pool_scores", "index_pool_weighted_query", "index_scores",
})
LINEAR_FAMILIES = frozenset({
    "recurrent_local", "recurrent_output", "triangular_solve",
    "gdn_prepare", "gdn_state", "gdn_output",
})
COLLECTIVE_FAMILIES = frozenset({
    "allgather", "allreduce", "alltoall", "alltoallv", "dcp_allgather",
    "reduce_scatter", "tp_allreduce", "engram_broadcast", "engram_ids", "p2p_send_recv",
})
VECTOR_FAMILIES = frozenset({
    "activation", "add", "add_rmsnorm", "add_rmsnorm_quant", "attention_merge", "attention_residual", "cache_store", "cast", "conv1d", "copy", "elementwise",
    "embedding", "engram_apply", "engram_gather", "engram_query", "fill", "geglu", "gdn_gating", "hbm_load", "histogram", "indexer_quant_cache", "kv_cache_write", "kv_cast", "kv_compress_epilog",
    "layernorm", "mhc", "multiply", "native_fusion", "pad", "quantize", "relu", "rmsnorm", "rmsnorm_quant", "rotary", "routing", "sigmoid", "silu", "state_gather", "state_transfer", "test",
    "sampling", "acceptance", "confidence", "situ", "softmax", "swiglu", "tensor_copy",
    "tensor_fill", "tensor_materialization", "tensor_select", "tensor_view",
    "state_scatter", "topk", "vector", "zero_fill",
})
CONTROL_FAMILIES = frozenset({
    "barrier", "event", "hccl_boundary", "token_commit",
    "state_publication", "state_publish",
})
TRANSFER_FAMILIES = frozenset({"cache_transfer", "kv_transfer", "offload", "pp_p2p", "transfer"})
PROJECTION_FAMILIES = frozenset({
    "gemm", "qkv_projection", "output_projection", "gate_up_projection",
    "down_projection", "projection", "router", "index_projection", "latent_projection",
    "lm_head", "ple_projection", "grouped_gemm",
})
LATENT_ATTENTION_RE = re.compile(r"^latent_attention(?:\d+)?$")
CHUNK_RECIPE_RE = re.compile(
    r"^(?:chunk_products|wy_transform|triangular_solve|recurrent_output)\d+$")


def _mechanism(family: str, recipe: str):
    if family in ATTENTION_FAMILIES or LATENT_ATTENTION_RE.match(recipe):
        return ATTENTION, "class_a", "tiled_flash_paged"
    if family in INDEXER_FAMILIES or recipe in INDEXER_TOPK_RECIPES:
        return INDEXER, "class_b", "tiled_sparse_indexer"
    if family in LINEAR_FAMILIES or CHUNK_RECIPE_RE.match(recipe):
        return LINEAR, "class_c", "chunked_linear_attention"
    if family in COLLECTIVE_FAMILIES:
        return COLLECTIVE, "class_e", "topology_collective"
    if family in CONTROL_FAMILIES:
        return CONTROL, "control", "declared_control_sync"
    if family in VECTOR_FAMILIES:
        return VECTOR, "class_d", VECTOR.submode_from_family(family, recipe)
    if family in PROJECTION_FAMILIES:
        return None, "matrix", "registered_matrix_program"
    if family in TRANSFER_FAMILIES:
        from .program import TransferRecipe
        return TransferRecipe(), "transfer", "declared_transfer"
    return None, "", ""


def resolve_physical_recipe(op, mechanisms=None):
    """Return the registered physical recipe, or raise the canonical error."""
    del mechanisms
    family = str(getattr(op, "family", ""))
    recipe = str(getattr(op, "recipe", ""))
    selected, mechanism, variant = _mechanism(family, recipe)
    if selected is None:
        raise ModelingError(
            f"unmodeled_operator_mechanism:{op.family}:{op.recipe}")
    return selected


def binding_for(op) -> MechanismBinding:
    family = str(getattr(op, "family", ""))
    recipe = str(getattr(op, "recipe", ""))
    selected, mechanism, variant = _mechanism(family, recipe)
    if selected is None:
        raise ModelingError(
            f"unmodeled_operator_mechanism:{op.family}:{op.recipe}")
    return MechanismBinding(str(getattr(op, "phase", "")), family, recipe,
                            mechanism, variant)


def physical_family_bindings() -> dict[str, object]:
    """Default family recipes installed ahead of caller overrides."""
    bindings = {family: ATTENTION for family in ATTENTION_FAMILIES}
    bindings.update({family: INDEXER for family in INDEXER_FAMILIES})
    bindings.update({family: LINEAR for family in LINEAR_FAMILIES})
    bindings.update({family: COLLECTIVE for family in COLLECTIVE_FAMILIES})
    bindings.update({family: VECTOR for family in VECTOR_FAMILIES})
    bindings.update({family: CONTROL for family in CONTROL_FAMILIES})
    return bindings


def uses_retained_source_plan(op) -> bool:
    """Recognize source contracts that carry the retained planner's inputs."""
    metadata = dict(op.metadata or ())
    if metadata.get("requested_abi") or metadata.get("abi"):
        return False
    if op.family == "attn_res_prefix" and "attn_res_view" in metadata:
        from mindie_agent.sim.prediction.operators.hyper_connections.family_attnres import RECIPE

        # Preserve the caller's per-owner service and prepared tensor view.
        return op.recipe == RECIPE
    if "megamoe_geometry" in metadata:
        from .operators.grouped_moe.common import contract_fields
        from .operators.mc2.megamoe import RECIPE

        # Aggregate routed work has no per-expert histogram for the grouped planner.
        return op.recipe == RECIPE and not {
            "matrix_group_rows", "group_rows", "expert_rows", "group_list",
        }.intersection(contract_fields(op))
    if metadata.get("implementation") == op.recipe and {
        "chunk", "lengths", "head_dim_k", "head_dim_v",
    }.issubset(metadata):
        from mindie_agent.sim.prediction.operators.linear_attention.gdn_chunk32 import (
            OUTPUT_RECIPE,
            PREPARE_RECIPE,
            STATE_RECIPE,
        )

        # The native Chunk32 caller supplies one leaf's layout and work contract.
        return op.recipe in {PREPARE_RECIPE, STATE_RECIPE, OUTPUT_RECIPE}
    if "mc2_v2_local" in metadata:
        from mindie_agent.sim.prediction.operators.mc2.mc2_local_caller import LOCAL

        # Preserve the retained local-caller lower bound for explicit V2 caller graphs.
        return op.recipe == LOCAL
    return False


def physical_recipe_bindings() -> dict[str, object]:
    """Default exact recipes, including call expanders and retained source plans.

    Kernel planning for owned recipe IDs goes through the family registry.
    These bindings also provide the legacy Chunk32 and aggregate MegaMoE
    source contracts and the attention call expanders.
    """
    from mindie_agent.sim.prediction.operators.hyper_connections.lowrank_hc_vector import (
        recipes as lowrank_hc_recipes,
    )
    from mindie_agent.sim.prediction.operators.linear_attention.gdn_chunk32 import (
        recipes as chunk32_recipes,
    )
    from mindie_agent.sim.prediction.operators.matrix.matrix_splitk import (
        ScopedRouterRecipe,
        build_router_splitk,
    )
    from mindie_agent.sim.prediction.operators.moe_routing.moe_gating_fusion import (
        ScopedGatingRecipe,
        build_moe_gating_topk,
    )
    from mindie_agent.sim.prediction.operators.moe_routing.moe_init_instructions import (
        ScopedMoeInitRoutingRecipe,
        build_moe_init_routing,
    )
    from mindie_agent.sim.prediction.operators.mx_quant_matrix.mxfp8_grouped import (
        ScopedSwigluRecipe,
        build_swiglu_mx_quant,
    )
    from mindie_agent.sim.prediction.operators.sparse_indexer.index_cache_writer import (
        recipes as cache_writer_recipes,
    )

    from .operators.attention import recipes as bsa_recipes
    from .operators.mc2.megamoe import recipes as megamoe_recipes
    from .operators.mla_prolog import recipes as prolog_v4_recipes
    from .operators.mla_prolog.draft_context import recipes as draft_context_recipes
    from .operators.sparse_indexer import recipes as scorer_recipes
    bindings = {recipe: INDEXER for recipe in INDEXER_TOPK_RECIPES}
    bindings.update({
        "moe_gating_topk": ScopedGatingRecipe(build_moe_gating_topk),
        "router_topk": ScopedGatingRecipe(build_moe_gating_topk),
        "route_pack": ScopedMoeInitRoutingRecipe(build_moe_init_routing),
        "moe_init_routing_v3": ScopedMoeInitRoutingRecipe(build_moe_init_routing),
        "moe_init_routing_v2": ScopedMoeInitRoutingRecipe(build_moe_init_routing),
        "router": ScopedRouterRecipe(build_router_splitk),
    })
    bindings.update({
        "dynamic_quantize": ScopedSwigluRecipe(build_swiglu_mx_quant),
        **{
            f"{family}_quantize": ScopedSwigluRecipe(build_swiglu_mx_quant)
            for family in ("swiglu", "situ", "geglu")
        },
    })
    for group in (
        cache_writer_recipes(),
        chunk32_recipes(),
        megamoe_recipes(),
        bsa_recipes(),
        scorer_recipes(),
        prolog_v4_recipes(),
        draft_context_recipes(),
        lowrank_hc_recipes(),
    ):
        bindings.update(group)
    return bindings
