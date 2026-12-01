# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure L2 RecipeBook dispatch engine, call expansion, and host/recurrent recipes.

[Role] Provide the canonical L2 ``RecipeBook`` selection/preparation/expansion
  engine, ``GENERIC_MATRIX_PROGRAM``, ``expand_call``, ``HostStaging``, and
  ``RecurrentScan`` (with O(1) indexed recurrent-scan lowering).
[Invariants] Explicit caller recipes and programs take strict precedence over
  injected defaults; ``select`` and ``expand`` caches are bounded. Zero imports
  from L3 ``operators`` or ``sharding``.
[Timeouts & Locks] Selection and expansion caches are bounded by
  ``_SELECT_CACHE_LIMIT`` and ``_EXPAND_CACHE_LIMIT``; no I/O or locks.
[Side-Effect Policy] Pure recipe lookup, call expansion, and lowering.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec

from .binding import Recipe, RecipeContext, TransferRecipe
from .pipeline import PipelinePhase, PipelineTemplate, PipelineTemplateProgram
from .stages import KernelProgram, Stage

GENERIC_MATRIX_PROGRAM = "matmul"
_SELECT_CACHE_LIMIT = 4096
_EXPAND_CACHE_LIMIT = 16384
_FULL_CLASS = 0
_TAIL_CLASS = 1
_STATE_SLOTS = 1
_OUTPUT_ORDINAL = 0
_PANEL_SLOT = 0


class FamilySpecProtocol(Protocol):
    """Typed L2 view of a governed operator family specification."""

    @property
    def name(self) -> str: ...

    @property
    def delegated_legacy_recipe_ids(self) -> frozenset[str]: ...

    @property
    def traffic_rewrite_capable(self) -> bool: ...


class FamilyRegistryProtocol(Protocol):
    """Typed L2 view of a governed family registry injected by L3 callers."""

    def match(self, op: OpSpec, /) -> FamilySpecProtocol | None: ...

    def spec_for_family(self, family: str, /) -> FamilySpecProtocol | None: ...


class ResolvedOperatorProtocol(Protocol):
    """Typed L2 view of a resolved operator returned by an L3 family dispatcher."""

    @property
    def recipe(self) -> Recipe: ...


class FamilyDispatcherProtocol(Protocol):
    """Typed L2 view of a governed family dispatcher injected by L3 callers."""

    registry: FamilyRegistryProtocol

    def resolve_plan(self, op: OpSpec, ctx: Any, /) -> ResolvedOperatorProtocol: ...


GovernedRecipeFactory = Callable[
    [FamilySpecProtocol, "RecipeBook", FamilyDispatcherProtocol], Recipe
]
OpRecipeSelector = Callable[
    ["RecipeBook", OpSpec, str, str, object], tuple[bool, Recipe | None]
]
OpRecipeAdapter = Callable[[Recipe, OpSpec, Mapping[str, object]], Recipe]
FallbackRecipeResolver = Callable[[OpSpec], Recipe]


def expand_call(op: OpSpec, kernels: Callable[[OpSpec], Sequence[OpSpec]]) -> tuple[OpSpec, ...]:
    """Expand one call-boundary ``OpSpec`` into child kernel ops plus join barrier."""
    children = tuple(kernels(op))
    ids = {child.op_id: op.op_id + "/" + child.op_id for child in children}
    meta = dict(op.metadata)
    semantic = {**meta.get("semantic_metadata", {}), **meta}
    scope = {key: semantic[key] for key in ("structure_block", "structure_role")
             if key in semantic}
    inherited = {key: value for key, value in op.metadata
                 if key in {"graph_captured", "graph_segment"}}
    declared = meta.get("native_call")
    shared_call = None
    if isinstance(declared, dict) and len(declared.get("kernels") or ()) > 1:
        shared_call = {
            **declared,
            "members": {
                "op_ids": [ids[child.op_id] for child in children],
                "charge": "call",
                "charge_note": "priced once at timing_owner.op_id",
            },
            "timing_owner": {"op_id": op.op_id, "scope": "call"},
        }

    def child_metadata(child: OpSpec) -> tuple[tuple[str, object], ...]:
        metadata = {**inherited, **dict(child.metadata), **scope}
        if shared_call is not None:
            metadata["native_call"] = shared_call
        return tuple(metadata.items())

    expanded = tuple(replace(
        child, op_id=ids[child.op_id],
        deps=tuple(dict.fromkeys((*op.deps, *(ids[dep] for dep in child.deps)))),
        stage=op.stage, layer=op.layer, requests=op.requests, phase=op.phase,
        stream=child.stream or op.stream,
        metadata=child_metadata(child),
    ) for child in children)
    consumed = {dep for child in children for dep in child.deps}
    terminal = tuple(ids[child.op_id] for child in children if child.op_id not in consumed)
    join = OpSpec(
        op.op_id, "barrier", op.phase, op.stage, op.layer, op.requests,
        op.semantic_shape, op.local_shape, op.padded_shape, op.launch_shape,
        deps=terminal or op.deps, stream=op.stream,
        metadata=(("expanded_implementation", op.recipe), *scope.items()),
    )
    return (*expanded, join)


@dataclass(frozen=True)
class RecipePolicy:
    """Typed L3 policy hooks injected downward into L2 ``RecipeBook``."""

    family_registry: FamilyRegistryProtocol | None = None
    family_dispatcher: FamilyDispatcherProtocol | None = None
    governed_recipe_factory: GovernedRecipeFactory | None = None
    strict_explicit_recipes: frozenset[str] = frozenset()
    projection_families: frozenset[str] = frozenset()
    fallback_resolver: FallbackRecipeResolver | None = None
    op_selector: OpRecipeSelector | None = None
    op_adapter: OpRecipeAdapter | None = None
    generic_grouped: Recipe | None = None


class RecipeBook:
    """Explicit implementation bindings; L3 operator catalogs inject defaults downward."""

    def __init__(
        self,
        recipes: Mapping[str, Recipe] | None = None,
        *,
        families: Mapping[str, Recipe] | None = None,
        default: Recipe | None = None,
        programs: Mapping[str, Recipe] | None = None,
        family_registry: FamilyRegistryProtocol | None = None,
        policy: RecipePolicy | None = None,
        default_recipes: Mapping[str, Recipe] | None = None,
        default_families: Mapping[str, Recipe] | None = None,
        default_programs: Mapping[str, Recipe] | None = None,
        explicit_recipe_ids: frozenset[str] = frozenset(),
    ):
        resolved = policy or RecipePolicy(family_registry=family_registry)
        if family_registry is not None and resolved.family_registry is None:
            resolved = replace(resolved, family_registry=family_registry)
        self._policy = resolved
        self._family_registry = resolved.family_registry
        self._generic_grouped = resolved.generic_grouped
        self._governed_recipes: dict[str, Recipe] = {}
        self._explicit_recipes = frozenset((recipes or {}).keys()) | frozenset(explicit_recipe_ids)
        self._caller_recipes = frozenset((recipes or {}).keys())
        self._caller_programs = frozenset((programs or {}).keys())
        self._explicit_families = frozenset((families or {}).keys())
        self._family_kinds: dict[str, object] = {}
        self.recipes: dict[str, Recipe] = {**(default_recipes or {}), **(recipes or {})}
        self.families: dict[str, Recipe] = {
            "recurrent_scan": RecurrentScan(),
            "engram_rh2d": HostStaging(),
            **(default_families or {}),
            **(families or {}),
        }
        self.programs: dict[str, Recipe] = {**(default_programs or {}), **(programs or {})}
        self.default = default
        self._select_id_cache: dict[int, tuple[object, Recipe]] = {}
        self._expand_id_cache: dict[int, tuple[object, tuple[OpSpec, ...]]] = {}
        self._prev_expand: tuple | None = None

    def _cache_select(self, op: object, recipe: Recipe) -> Recipe:
        if len(self._select_id_cache) >= _SELECT_CACHE_LIMIT:
            self._select_id_cache.clear()
        self._select_id_cache[id(op)] = (op, recipe)
        return recipe

    def _governed_recipe(self, spec: FamilySpecProtocol) -> Recipe:
        cached = self._governed_recipes.get(spec.name)
        if cached is not None:
            return cached
        factory = self._policy.governed_recipe_factory
        dispatcher = self._policy.family_dispatcher
        if factory is None or dispatcher is None:
            raise ModelingError(f"governed_recipe_factory_missing:{spec.name}")
        planned = factory(spec, self, dispatcher)
        self._governed_recipes[spec.name] = planned
        return planned

    def select(self, op: OpSpec) -> Recipe:
        hit = self._select_id_cache.get(id(op))
        if hit is not None and hit[0] is op:
            return hit[1]
        from ..mechanism import PlannedRecipe
        policy = self._policy
        if op.plan_required:
            recipe = self.recipes.get(op.recipe)
            if recipe is None and op.recipe in policy.strict_explicit_recipes:
                raise ModelingError(f"source_plan_binding_required:{op.recipe}")
            if op.recipe and op.recipe not in self._caller_recipes and not (
                op.source_boundary == "call" and isinstance(recipe, PlannedRecipe)
                and recipe.kernels is not None
            ):
                governed = (
                    self._family_registry.match(op)
                    if self._family_registry is not None else None
                )
                if governed is not None:
                    recipe = self._governed_recipe(governed)
            if not isinstance(recipe, PlannedRecipe):
                raise ModelingError(f"source_plan_binding_required:{op.recipe}")
            if op.source_boundary == "call" and recipe.kernels is None:
                raise ModelingError(f"source_kernel_expansion_required:{op.recipe}")
            return self._cache_select(op, recipe)
        meta = dict(op.metadata) if op.metadata else {}
        view = dict(meta.get("attention_tensor_view") or {})
        recipe_name = str(getattr(op, "recipe", ""))
        family_name = str(getattr(op, "family", ""))
        legacy_recover_commit = (
            recipe_name == "recover_ssm_commit" and family_name == "elementwise"
            and not any(k in meta for k in ("lengths", "sequence_lengths", "sequence_tokens"))
        )
        governed = (
            None if (legacy_recover_commit or self._family_registry is None)
            else self._family_registry.match(op)
        )
        exact_governed = governed if recipe_name else None
        explicit = (
            exact_governed is not None or recipe_name in self._explicit_recipes
            or family_name in self._explicit_families
        )
        kind = meta.get("program_kind")
        if (
            not explicit and kind == "dense_latent_attention_generic"
            and view.get("kind") == "dense_paged_latent"
            and "latent_attention_schedule" in meta
        ):
            recipe = self.programs.get("dense_latent_attention")
            if isinstance(recipe, PlannedRecipe):
                return self._cache_select(op, recipe)
        handled = False
        recipe: Recipe | None = None
        if recipe_name in self._caller_recipes:
            recipe, handled = self.recipes[recipe_name], True
        elif exact_governed is not None:
            recipe, handled = self._governed_recipe(exact_governed), True
        elif kind in self._caller_programs and (
            kind == family_name or kind != GENERIC_MATRIX_PROGRAM
        ):
            recipe, handled = self.programs[kind], True
        elif family_name in self._explicit_families and family_name != "grouped_gemm":
            recipe, handled = self.families[op.family], True
        elif policy.op_selector is not None:
            handled, recipe = policy.op_selector(self, op, recipe_name, family_name, kind)
        if not handled:
            if governed is not None and (
                family_name == "rotary" or family_name not in self.families
            ):
                recipe = self._governed_recipe(governed)
            else:
                fam_spec = (
                    self._family_registry.spec_for_family(family_name)
                    if self._family_registry is not None else None
                )
                if (
                    recipe_name and fam_spec is not None
                    and fam_spec.name == "rotary"
                    and recipe_name not in self.recipes
                    and recipe_name not in fam_spec.delegated_legacy_recipe_ids
                ):
                    raise ModelingError(
                        f"unregistered_operator_recipe:{family_name}:{recipe_name}"
                    )
                recipe = self.recipes.get(
                    recipe_name, self.families.get(op.family, self.programs.get(kind))
                )
        if recipe is None:
            if family_name in policy.projection_families:
                recipe = self.programs.get("matmul")
            elif self.default is not None:
                recipe = self.default
            elif policy.fallback_resolver is not None:
                recipe = policy.fallback_resolver(op)
            else:
                raise ModelingError(f"unmodeled_operator_mechanism:{family_name}:{recipe_name}")
        if policy.op_adapter is not None:
            recipe = policy.op_adapter(recipe, op, meta)
        return self._cache_select(op, recipe)

    def prepare(self, op, geometry):
        recipe = self.select(op)
        if op.source_boundary == "call":
            raise ModelingError(f"source_call_requires_kernel_expansion:{op.recipe}")
        prepare_fn = getattr(recipe, "prepare", None)
        return prepare_fn(op, geometry) if callable(prepare_fn) else (op, recipe)

    def _expand_one(self, op, planned_cls) -> tuple[OpSpec, ...]:
        cache = self._expand_id_cache
        hit = cache.get(id(op))
        if hit is not None and hit[0] is op:
            return hit[1]
        recipe = self.select(op)
        items = (
            expand_call(op, recipe.kernels)
            if (isinstance(recipe, planned_cls) and recipe.kernels
                and op.source_boundary != "kernel")
            else (op,)
        )
        if len(cache) >= _EXPAND_CACHE_LIMIT:
            cache.clear()
        cache[id(op)] = (op, items)
        return items

    def expand(self, ops):
        from ..mechanism import PlannedRecipe
        is_tup = ops.__class__ is tuple
        if is_tup and self._prev_expand is not None:
            p_ops, p_one_to_one, p_res = self._prev_expand
            if ops is p_ops:
                return p_res
            if p_one_to_one and len(ops) == len(p_ops):
                result = None
                still_1to1 = True
                for idx, (op, pop) in enumerate(zip(ops, p_ops)):
                    if op is pop:
                        if result is not None:
                            result.append(p_res[idx])
                        continue
                    if result is None:
                        result = list(p_res[:idx])
                    items = self._expand_one(op, PlannedRecipe)
                    if len(items) != 1:
                        still_1to1 = False
                    result.extend(items)
                if result is None:
                    self._prev_expand = (ops, True, p_res)
                    return p_res
                out = tuple(result)
                self._prev_expand = (ops, still_1to1, out)
                return out
        result_list = []
        one_to_one = True
        for op in ops:
            items = self._expand_one(op, PlannedRecipe)
            if len(items) != 1:
                one_to_one = False
            result_list.extend(items)
        out = tuple(result_list)
        if is_tup:
            self._prev_expand = (ops, one_to_one, out)
        return out

    @staticmethod
    def _mapping_factories() -> dict[str, Callable[..., Recipe]]:
        """Return pure L2 infrastructure constructors for declarative bindings."""
        from mindie_agent.sim.prediction.collectives.ring_pairwise import (
            OneShotCollective,
            PairwiseCollective,
            RingCollective,
        )


        return {
            "transfer": TransferRecipe,
            "recurrent_scan": RecurrentScan,
            "ring_collective": RingCollective,
            "pairwise_collective": PairwiseCollective,
            "oneshot_collective": OneShotCollective,
        }

    @staticmethod
    def _build_entries(values, factories) -> dict[str, Recipe]:
        return {
            name: factories[value["kind"]](**{k: v for k, v in value.items() if k != "kind"})
            for name, value in values.items()
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object], *, family_registry: FamilyRegistryProtocol | None = None) -> "RecipeBook":
        """Build a pure L2 ``RecipeBook`` from declarative L2 mapping entries."""
        factories = cls._mapping_factories()
        book = cls(
            cls._build_entries(raw.get("recipes", {}), factories),
            families=cls._build_entries(raw.get("families", {}), factories),
            programs=cls._build_entries(raw.get("programs", {}), factories),
            family_registry=family_registry,
        )
        book._family_kinds = {
            name: value.get("kind") for name, value in (raw.get("families") or {}).items()
            if isinstance(value, Mapping)
        }
        return book


class HostStaging:
    """CPU lookup, host-vector decode and H2D transfer over qualified work keys."""

    def lower(self, context: RecipeContext):
        names, work = context.resource_names, dict(context.work)
        roles = ("host_memory", "host_vector", "h2d")
        if any(role not in names for role in roles):
            raise ModelingError("host_staging_requires_host_memory_host_vector_h2d_rates")
        if any(names[role] not in work for role in roles):
            raise ModelingError("host_staging_requires_bound_host_and_h2d_work")
        memory = {names["host_memory"]: work.pop(names["host_memory"])}
        compute = {names["host_vector"]: work.pop(names["host_vector"])}
        return KernelProgram((
            Stage("lookup", memory), Stage("decode", compute, after=("lookup",)),
            Stage("transfer", work, after=("decode",)),
        ), context.minimum_ms)


@dataclass(frozen=True)
class _ScanGeometry:
    count: int
    chunk: int
    tokens: int
    heads: int
    chunk_vector_ops: float
    chunk_valid_counts: tuple[int, ...] = ()


def _scan_geometry(context: RecipeContext) -> _ScanGeometry:
    metadata = dict(context.op.metadata)
    try:
        count = int(metadata["chunks"])
        chunk = int(metadata["chunk"])
        tokens = int(metadata["tokens"])
        heads = int(metadata["heads"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelingError("recurrent_scan_geometry_missing") from exc
    if count < 0 or chunk < 1 or tokens < 0 or heads < 1:
        raise ModelingError("recurrent_scan_geometry_invalid")
    raw_seqs = metadata.get("sequence_tokens")
    if raw_seqs:
        seq_lens = tuple(int(v) for v in raw_seqs if int(v) > 0)
        if sum(seq_lens) != tokens:
            raise ModelingError("recurrent_scan_chunk_count_mismatch")
        valid_counts = tuple(sorted((
            min(chunk, q_len - off)
            for q_len in seq_lens
            for off in range(0, q_len, chunk)
        ), reverse=True))
        if count != len(valid_counts):
            raise ModelingError("recurrent_scan_chunk_count_mismatch")
    else:
        expected = ((tokens + chunk - 1) // chunk) if tokens else 0
        if count != expected:
            raise ModelingError("recurrent_scan_chunk_count_mismatch")
        valid_counts = ()
    return _ScanGeometry(
        count, chunk, tokens, heads,
        float(metadata.get("chunk_vector_ops", 0)),
        valid_counts,
    )


def _scan_tile_stages(context: RecipeContext, geometry: _ScanGeometry, valid: int) -> tuple[Stage, ...]:
    matrix = context.resource_names["cube"]
    vector = context.resource_names["vector"]
    cap = {matrix: min(1, geometry.heads / context.core_count) * context.rates[matrix]}
    fraction = float(valid) / float(geometry.tokens) if geometry.tokens else 0
    work = {}
    for key, amount in context.work.items():
        if key == matrix:
            work[key] = amount * fraction
        elif key == vector and 0 < geometry.chunk_vector_ops <= amount:
            work[key] = (
                geometry.chunk_vector_ops * (1 / geometry.count)
                + (amount - geometry.chunk_vector_ops) * fraction)
        elif key == vector:
            work[key] = amount * fraction
        else:
            work[key] = amount * (1 / geometry.count)
    first = {matrix: work.get(matrix, 0) * 0.5}
    last = dict(work)
    last[matrix] = work.get(matrix, 0) * 0.5
    vector_work = {vector: last.pop(vector, 0)}
    return (
        Stage("c1", first, caps=cap),
        Stage("delta", vector_work, after=("c1",)),
        Stage("c2_update", last, after=("delta",), caps=cap),
    )


def _recurrent_scan_classes(context: RecipeContext, geometry: _ScanGeometry) -> tuple[PipelinePhase, ...]:
    if geometry.count <= 0:
        return ()
    if geometry.chunk_valid_counts:
        distinct = tuple(dict.fromkeys(geometry.chunk_valid_counts))
        return tuple(
            PipelinePhase(
                "recurrent_full" if idx == 0 else f"recurrent_tail_{val}",
                _scan_tile_stages(context, geometry, val),
                1,
            )
            for idx, val in enumerate(distinct)
        )
    full_valid = min(geometry.chunk, geometry.tokens)
    phases = [PipelinePhase(
        "recurrent_full", _scan_tile_stages(context, geometry, full_valid), 1)]
    tail = geometry.tokens - (geometry.count - 1) * geometry.chunk
    if 0 < tail < geometry.chunk:
        phases.append(PipelinePhase(
            "recurrent_tail", _scan_tile_stages(context, geometry, tail), 1))
    return tuple(phases)


def lower_recurrent_scan(context: RecipeContext) -> PipelineTemplateProgram:
    """Construct the indexed finite recurrent template in O(1) work."""
    geometry = _scan_geometry(context)
    phases = _recurrent_scan_classes(context, geometry)
    total = geometry.count
    per_index: tuple[tuple[int, int], ...] | None = None
    full_count = geometry.count - 1 if len(phases) > 1 else geometry.count
    if geometry.chunk_valid_counts:
        distinct = tuple(dict.fromkeys(geometry.chunk_valid_counts))
        class_by_valid = {val: idx for idx, val in enumerate(distinct)}
        band_end_by_valid: dict[int, int] = {}
        running = 0
        for val in distinct:
            running += geometry.chunk_valid_counts.count(val)
            band_end_by_valid[val] = running
        per_index = tuple(
            (class_by_valid[val], band_end_by_valid[val])
            for val in geometry.chunk_valid_counts
        )

    def index_of(index: int) -> tuple[int, int, int, int, int]:
        if index < 0 or index >= total:
            raise ModelingError(f"recurrent_template_index_out_of_range:{index}")
        if per_index is not None:
            cls_id, band_end = per_index[index]
        elif len(phases) > 1 and index >= full_count:
            cls_id, band_end = _TAIL_CLASS, total
        else:
            cls_id, band_end = _FULL_CLASS, full_count
        return (cls_id, band_end, _OUTPUT_ORDINAL, index, _PANEL_SLOT)

    template = PipelineTemplate(
        owner=0, slots=_STATE_SLOTS, phases=phases,
        setup_ms=context.setup_ms, minimum_ms=context.minimum_ms,
        indexed_panels=total, index_of=index_of,
        tile_factory_calls=len(phases), phase_objects=len(phases),
        static_phase_classes=len(phases),
    )
    return PipelineTemplateProgram(template)


class RecurrentScan:
    """C1 -> vector delta -> C2 -> state update for each dependent chunk."""

    def lower(self, context: RecipeContext) -> PipelineTemplateProgram:
        return lower_recurrent_scan(context)
