# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L3 operator & sharding RecipeBook assembly and declarative factory catalog.

[Role] Populate L2 ``RecipeBook`` instances with governed operator-family
  defaults, physical recipe bindings, sharding/protocol recipes, and operator
  source-interface selectors/adapters.
[Invariants] Explicit caller recipes and programs take strict precedence over
  automatic physical defaults. Every bound device recipe resolves to a governed
  ``prediction/operators/<family>/`` or ``prediction/sharding/`` owner (AG006).
[Timeouts & Locks] Pure in-memory registry assembly; no I/O or locks.
[Side-Effect Policy] Returns freshly constructed ``RecipeBook`` instances.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeVar

from mindie_agent.sim.schema.operators import OpSpec

from ..program.binding import Recipe
from ..program.recipes import RecipeBook, RecipePolicy

_BookT = TypeVar("_BookT", bound=RecipeBook)
_GENERIC_GROUPED_RECIPES = frozenset({"balanced_grouped_gate_up", "balanced_grouped_down"})


def _l3_op_selector(
    book: RecipeBook, op: OpSpec, recipe_name: str, family_name: str, kind: object,
) -> tuple[bool, Recipe | None]:
    if family_name in {"gate_up_projection", "down_projection"}:
        from .mx_quant_matrix.shared_w4a8 import (
            config_from_op as _shared_config,
        )
        from .mx_quant_matrix.shared_w4a8 import (
            matches_source_interface as _shared_match,
        )
        from .mx_quant_matrix.shared_w4a8 import (
            recipe as _shared_recipe,
        )
        if _shared_match(op):
            _shared_config(op)
            return True, _shared_recipe()
        return True, book.recipes.get(recipe_name, book.families.get(op.family, book.programs.get(kind)))
    if family_name == "grouped_gemm" and "grouped_gemm" in book._explicit_families and recipe_name in _GENERIC_GROUPED_RECIPES:
        recipe = book.families["grouped_gemm"]
        if book._family_kinds.get("grouped_gemm") == "ascend_mxa8w4_nznk":
            from .mx_quant_matrix.mxfp4_grouped import config_from_op as _mxfp4_config
            from .mx_quant_matrix.mxfp4_grouped import matches_source_interface
            if not matches_source_interface(op):
                recipe = book._generic_grouped
            else:
                _mxfp4_config(op)
        return True, recipe
    return False, None


def _l3_op_adapter(recipe: Recipe, op: OpSpec, meta: Mapping[str, object]) -> Recipe:
    if "matrix_group_rows" in meta:
        from .grouped_moe.grouped_rows import adapt
        return adapt(recipe, op)
    from .grouped_moe.expected_grouped import adapt
    return adapt(recipe, op)


def mapping_factories() -> dict[str, Callable[..., Recipe]]:
    """Return all L2 infrastructure and L3 operator constructors for declarative bindings."""
    from .attention.attention_decode import staged_gqa_decode
    from .attention.attention_prefill import staged_gqa_prefill
    from .attention.batch_prefix_attention import BatchPrefixAttention
    from .collectives.direct_peer import DirectPeerCollective
    from .grouped_moe.bf16_grouped import recipe as bf16_grouped
    from .matrix.matrix import HierarchicalMatmul, TiledMatmul
    from .matrix.matrix_mapping import MappedMatmul
    from .matrix.matrix_phase import PhaseMatmul
    from .matrix.matrix_steady import SteadyMatmul
    from .mx_quant_matrix.mxfp4_grouped import recipe as mxa8w4_nznk
    from .mx_quant_matrix.mxfp8_grouped import recipe as mxfp8_grouped
    from .paged_mla.indexed_attention import recipe as indexed_attention
    from .paged_mla.indexed_quant_attention import recipe as indexed_quant_attention
    from .recurrent.state_program import RecurrentVector
    from .sparse_indexer.batch_prefix_indexer import BatchPrefixIndexer
    from .vector import TiledPointwise
    from .vector.tensor_copy import recipe as aiv_tensor_copy

    return {
        **RecipeBook._mapping_factories(),
        "tiled_matmul": TiledMatmul, "hierarchical_matmul": HierarchicalMatmul,
        "mapped_matmul": MappedMatmul, "phase_matmul": PhaseMatmul, "steady_matmul": SteadyMatmul,
        "indexed_attention_pipeline": indexed_attention,
        "indexed_attention_packed_int8": indexed_quant_attention,
        "staged_gqa_decode": staged_gqa_decode, "staged_gqa_prefill": staged_gqa_prefill,
        "batch_prefix_attention": BatchPrefixAttention, "batch_prefix_indexer": BatchPrefixIndexer,
        "recurrent_vector": RecurrentVector, "tiled_pointwise": TiledPointwise,
        "aiv_tensor_copy": aiv_tensor_copy, "ascend_mxa8w4_nznk": mxa8w4_nznk,
        "ascend_bf16_grouped": bf16_grouped, "ascend_mxfp8_grouped_nz": mxfp8_grouped,
        "direct_peer_collective": DirectPeerCollective,
    }


def build_recipe_book(
    recipes: Mapping[str, Recipe] | None = None,
    *,
    families: Mapping[str, Recipe] | None = None,
    default: Recipe | None = None,
    programs: Mapping[str, Recipe] | None = None,
    family_registry=None,
    book_cls: type[_BookT] = RecipeBook,
) -> _BookT:
    """Build a ``RecipeBook`` populated with all governed L3 operator defaults."""
    from ..mechanism import PlannedRecipe
    from ..physical_recipe_registry import (
        PROJECTION_FAMILIES,
        physical_family_bindings,
        physical_recipe_bindings,
        resolve_physical_recipe,
    )
    from .attention.batch_prefix_attention import RECIPE as _batch_prefix_attn
    from .linear_attention.gdn_decode import RECIPE_IDS as _gdn_decode_recipes
    from .matrix.matrix_mapping import MappedMatmul
    from .matrix.matrix_steady import SteadyMatmul
    from .mla.generic_latent_attention import build as _generic_latent_build
    from .recurrent.state_program import RecurrentVector
    from .registry import FamilyDispatcher, builtin_family_registry, make_governed_recipe
    from .sparse_indexer.batch_prefix_indexer import RECIPE as _batch_prefix_idx

    generic_grouped = (programs or {}).get("matmul", MappedMatmul())
    balanced_matrix = (families or {}).get("grouped_gemm", generic_grouped)
    registry = builtin_family_registry() if family_registry is None else family_registry
    policy = RecipePolicy(
        family_registry=registry,
        family_dispatcher=FamilyDispatcher(registry),
        governed_recipe_factory=make_governed_recipe,
        strict_explicit_recipes=frozenset(_gdn_decode_recipes),
        projection_families=PROJECTION_FAMILIES,
        fallback_resolver=resolve_physical_recipe,
        op_selector=_l3_op_selector,
        op_adapter=_l3_op_adapter,
        generic_grouped=generic_grouped,
    )
    return book_cls(
        recipes, families=families, default=default, programs=programs, policy=policy,
        default_recipes={
            **physical_recipe_bindings(),
            "balanced_grouped_gate_up": balanced_matrix, "balanced_grouped_down": balanced_matrix,
            "batch_prefix_attention": _batch_prefix_attn, "batch_prefix_indexer": _batch_prefix_idx,
        },
        default_families={
            **physical_family_bindings(),
            "recurrent_vector": RecurrentVector(),
            "grouped_gemm": (programs or {}).get("matmul", SteadyMatmul()),
        },
        default_programs={
            "matmul": SteadyMatmul(),
            "dense_latent_attention": PlannedRecipe(_generic_latent_build),
        },
        explicit_recipe_ids=frozenset({"batch_prefix_attention", "batch_prefix_indexer"}),
    )


def recipe_book_from_mapping(
    raw: Mapping[str, object], *, family_registry=None, book_cls: type[_BookT] = RecipeBook,
) -> _BookT:
    """Build a full L3 ``RecipeBook`` from a declarative case ``runtime.kernels`` mapping."""
    from ..mechanism import PlannedRecipe
    from ..operators.context_parallel import recipes as cp_graph_recipes
    from ..program.implementation_registry import recipes as implementation_recipes
    from . import grouped_moe, hyper_connections, linear_attention, mc2
    from .collectives.hccl_graph import recipes as hccl_recipes
    from .kda.family_kda_recurrent import recipes as kda_recurrent_recipes
    from .linear_attention.common import CHUNK32_KERNELS
    from .mc2.mc2_graph import recipes as native_moe_recipes
    from .sparse_indexer.sparse_kv_offload import recipes as sparse_kv_offload_recipes

    factories = mapping_factories()
    declared_recipes = RecipeBook._build_entries(raw.get("recipes", {}), factories)
    explicit = {
        **native_moe_recipes(raw), **hccl_recipes(raw), **sparse_kv_offload_recipes(),
        **cp_graph_recipes(), **implementation_recipes(raw.get("lowerings", {})),
        **kda_recurrent_recipes(),
        "attn_res_fwd": hyper_connections.GovernedAttnResRecipe(hyper_connections.build),
        "mc2_all_gather_matmul": PlannedRecipe(mc2.build),
        "mc2_matmul_reduce_scatter": PlannedRecipe(mc2.build),
        **declared_recipes,
    }
    book = build_recipe_book(
        explicit,
        families=RecipeBook._build_entries(raw.get("families", {}), factories),
        programs=RecipeBook._build_entries(raw.get("programs", {}), factories),
        family_registry=family_registry, book_cls=book_cls,
    )
    governed_builders = {
        "megamoe_arch35": grouped_moe.build, "arch22_v2_caller_local": mc2.build,
        **dict.fromkeys(CHUNK32_KERNELS, linear_attention.build),
    }
    for recipe_id in governed_builders.keys() & (book.recipes.keys() - declared_recipes.keys()):
        book.recipes[recipe_id] = PlannedRecipe(governed_builders[recipe_id])
    book._caller_recipes = frozenset(declared_recipes)
    book._family_kinds = {
        name: value.get("kind") for name, value in (raw.get("families") or {}).items()
        if isinstance(value, Mapping)
    }
    return book


__all__ = ["build_recipe_book", "mapping_factories", "recipe_book_from_mapping"]
