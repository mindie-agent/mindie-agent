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

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypeAlias, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec

from .binding import Recipe, RecipeContext, TransferRecipe
from .implementation_audit import capture_segment_key
from .pipeline import PipelinePhase, PipelineTemplate, PipelineTemplateProgram
from .stages import KernelProgram, Stage

if TYPE_CHECKING:
    from ..mechanism import Geometry, PlannedRecipe

RecipeBinding: TypeAlias = "Recipe | PlannedRecipe"


_RecentExpansion: TypeAlias = tuple[tuple[OpSpec, ...], bool, tuple[OpSpec, ...]]


class _RecipeFactory(Protocol):
    def __call__(self, **fields: JsonValue) -> RecipeBinding: ...


@runtime_checkable
class _RecipePreparer(Protocol):
    def prepare(self, op: OpSpec, geometry: Geometry, /) -> tuple[OpSpec, Recipe]: ...

GENERIC_MATRIX_PROGRAM = "matmul"
_SELECT_CACHE_LIMIT = 4096
_EXPAND_CACHE_LIMIT = 16384
_FULL_CLASS = 0
_TAIL_CLASS = 1
_STATE_SLOTS = 1
_OUTPUT_ORDINAL = 0
_PANEL_SLOT = 0


def expand_call(op: OpSpec, kernels: Callable[[OpSpec], Sequence[OpSpec]]) -> tuple[OpSpec, ...]:
    """Expand one call-boundary ``OpSpec`` into child kernel ops plus join barrier."""
    children = tuple(kernels(op))
    ids = {child.op_id: op.op_id + "/" + child.op_id for child in children}
    segment = capture_segment_key(op)
    source_capture = op.capture_replay
    source_segment = Slot.of(segment) if segment is not None else EMPTY_SLOT
    declared = op.execution.lowering.native_call

    def expand_child(child: OpSpec) -> OpSpec:
        expanded = replace(
            child, op_id=ids[child.op_id],
            deps=tuple(dict.fromkeys((*op.deps, *(ids[dep] for dep in child.deps)), False)),
            stage=op.stage, layer=op.layer, requests=op.requests, phase=op.phase,
            stream=child.stream or op.stream,
        )
        source_lowering = op.execution.lowering
        lowering = expanded.execution.lowering
        lowering = replace(
            lowering,
            native_call=declared if declared.present else lowering.native_call,
            structure_block=(source_lowering.structure_block if source_lowering.structure_block.present
                             else lowering.structure_block),
            structure_role=(source_lowering.structure_role if source_lowering.structure_role.present
                            else lowering.structure_role),
        )
        expanded = expanded.with_execution(replace(expanded.execution, lowering=lowering))
        if op.capture.present or expanded.capture.present or source_segment.present:
            capture = expanded.capture_replay
            expanded = expanded.with_capture(replace(
                capture,
                layer=Slot.of(op.layer),
                segment=capture.segment if capture.segment.present else source_segment,
                graph_captured=(capture.graph_captured if capture.graph_captured.present
                                else source_capture.graph_captured),
                mode=capture.mode if capture.mode.present else source_capture.mode,
                graph_replay_scope=(capture.graph_replay_scope if capture.graph_replay_scope.present
                                    else source_capture.graph_replay_scope),
            ))
        return expanded

    expanded = tuple(expand_child(child) for child in children)
    consumed = {dep for child in children for dep in child.deps}
    terminal = tuple(ids[child.op_id] for child in children if child.op_id not in consumed)
    join = OpSpec(
        op.op_id, "barrier", op.phase, op.stage, op.layer, op.requests,
        op.semantic_shape, op.local_shape, op.padded_shape, op.launch_shape,
        precision_abi=EMPTY_SLOT, dtype=op.dtype, deps=terminal or op.deps, stream=op.stream,
    )
    lowering = replace(
        join.execution.lowering,
        structure_block=op.execution.lowering.structure_block,
        structure_role=op.execution.lowering.structure_role,
    )
    join = join.with_execution(replace(join.execution, lowering=lowering))
    if op.capture.present or source_segment.present:
        join = join.with_capture(replace(
            join.capture_replay,
            segment=source_segment, segment_ordinal=source_capture.segment_ordinal,
            graph_captured=source_capture.graph_captured, mode=source_capture.mode,
            graph_replay_scope=source_capture.graph_replay_scope,
        ))
    return (*expanded, join)


# These families resolve their physical implementations through the leaf registry.
HUB_BOUND_OPERATOR_FAMILIES = frozenset({
    "attention", "mla", "paged_mla", "flash_mla", "compressed_attention", "indexed_attention",
    "qf", "mla_prolog", "sparse_indexer", "indexer", "index_pool",
    "dcp_logsumexp_attention_update", "attention_merge", "attention_residual", "attn_res_prefix",
    "activation", "add", "add_rmsnorm", "add_rmsnorm_quant", "cache_store",
    "candidate_blocks", "cast", "conv1d", "copy", "elementwise", "embedding",
    "engram_apply", "engram_gather", "engram_query", "fill", "geglu", "gdn_gating",
    "hbm_load", "histogram", "indexer_quant_cache", "kv_cache_write", "kv_cast",
    "kv_compress", "kv_compress_epilog", "layernorm", "mhc", "mul", "pad",
    "quantize", "relu", "rmsnorm", "rmsnorm_quant", "rotary", "routing", "sigmoid",
    "silu", "state_gather", "state_transfer", "sampling", "acceptance", "confidence",
    "situ", "softmax", "softplus", "swiglu", "tensor_copy", "tensor_fill",
    "tensor_materialization", "tensor_select", "state_scatter",
    "topk", "vector", "zero_fill", "causal_conv", "recurrent_vector",
    "linear_attention", "recurrent_scan", "recurrent_local", "recurrent_output", "triangular_solve",
    "gdn", "gdn_prepare", "gdn_state", "gdn_output", "kda", "moe_routing", "moe_transport", "mc2_protocol", "megamoe",
    "sharedkv", "triton", "diffusion", "norm_rope_concat", "native_fusion", "short_convolution", "causal_conv1d_fn",
    "moe_init_routing", "moe_group_list", "dequant_swiglu_quant",
})


def uses_leaf_program(op: OpSpec) -> bool:
    return op.family in HUB_BOUND_OPERATOR_FAMILIES or op.recipe == "megamoe_arch35"


class ExecutionPrograms:
    """Explicit implementation bindings; L3 operator catalogs inject defaults downward."""

    def __init__(
        self,
        recipes: Mapping[str, RecipeBinding] | None = None,
        *,
        families: Mapping[str, RecipeBinding] | None = None,
        default: RecipeBinding | None = None,
        programs: Mapping[str, RecipeBinding] | None = None,
        default_recipes: Mapping[str, RecipeBinding] | None = None,
        default_families: Mapping[str, RecipeBinding] | None = None,
        default_programs: Mapping[str, RecipeBinding] | None = None,
    ) -> None:
        self._explicit_recipes = frozenset(recipes or {})
        self._caller_recipes = self._explicit_recipes
        self._caller_programs = frozenset(programs or {})
        self._explicit_families = frozenset(families or {})
        self.recipes: dict[str, RecipeBinding] = {**(default_recipes or {}), **(recipes or {})}
        self.families: dict[str, RecipeBinding] = {
            "recurrent_scan": RecurrentScan(),
            "engram_rh2d": HostStaging(),
            **(default_families or {}),
            **(families or {}),
        }
        self.programs: dict[str, RecipeBinding] = {**(default_programs or {}), **(programs or {})}
        self.default = default
        self._select_id_cache: dict[int, tuple[OpSpec, RecipeBinding]] = {}
        self._expand_id_cache: dict[int, tuple[OpSpec, tuple[OpSpec, ...]]] = {}
        self._prev_expand: _RecentExpansion | None = None

    def _cache_select(self, op: OpSpec, recipe: RecipeBinding) -> RecipeBinding:
        if len(self._select_id_cache) >= _SELECT_CACHE_LIMIT:
            self._select_id_cache.clear()
        self._select_id_cache[id(op)] = (op, recipe)
        return recipe

    def select(self, op: OpSpec) -> RecipeBinding:
        hit = self._select_id_cache.get(id(op))
        if hit is not None and hit[0] is op:
            return hit[1]
        from ..mechanism import PlannedRecipe

        recipe = self.recipes.get(op.recipe)
        if op.plan_required:
            if not isinstance(recipe, PlannedRecipe):
                raise ModelingError(f"source_plan_binding_required:{op.recipe}")
            if op.source_boundary == "call" and recipe.kernels is None:
                raise ModelingError(f"source_kernel_expansion_required:{op.recipe}")
        elif recipe is None:
            kind = op.execution.lowering.program_kind
            program_kind = kind.text_or("")
            if program_kind in self._caller_programs:
                recipe = self.programs[program_kind]
            else:
                recipe = self.families.get(op.family, self.programs.get(program_kind))
            if recipe is None:
                recipe = self.default
            if recipe is None:
                raise ModelingError(f"unmodeled_operator_mechanism:{op.family}:{op.recipe}")
        return self._cache_select(op, recipe)

    def prepare(self, op: OpSpec, geometry: Geometry) -> tuple[OpSpec, Recipe]:
        recipe = self.select(op)
        if op.source_boundary == "call":
            raise ModelingError(f"source_call_requires_kernel_expansion:{op.recipe}")
        if TYPE_CHECKING:
            assert isinstance(recipe, _RecipePreparer)
        prepare_fn = None
        with suppress(AttributeError):
            prepare_fn = recipe.prepare
        return prepare_fn(op, geometry) if callable(prepare_fn) else (op, recipe)

    def _expand_one(self, op: OpSpec, planned_cls: type[PlannedRecipe]) -> tuple[OpSpec, ...]:
        if (uses_leaf_program(op) and op.source_boundary != "call"
                and op.recipe not in self.recipes):
            return (op,)
        cache = self._expand_id_cache
        hit = cache.get(id(op))
        if hit is not None and hit[0] is op:
            return hit[1]
        recipe = self.recipes.get(op.recipe)
        if op.source_boundary == "call" and (not isinstance(recipe, planned_cls) or recipe.kernels is None):
            raise ModelingError(f"source_kernel_expansion_required:{op.recipe}")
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

    def expand(self, ops: Iterable[OpSpec]) -> tuple[OpSpec, ...]:
        from ..mechanism import PlannedRecipe

        is_tup = ops.__class__ is tuple
        if is_tup and self._prev_expand is not None:
            if TYPE_CHECKING:
                assert isinstance(ops, tuple)
                exact_ops: tuple[OpSpec, ...] = ops
            else:
                exact_ops = ops
            p_ops, p_one_to_one, p_res = self._prev_expand
            if exact_ops is p_ops:
                return p_res
            if p_one_to_one and len(exact_ops) == len(p_ops):
                result = None
                still_1to1 = True
                for idx, (op, pop) in enumerate(zip(exact_ops, p_ops, strict=True)):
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
                    self._prev_expand = (exact_ops, True, p_res)
                    return p_res
                out = tuple(result)
                self._prev_expand = (exact_ops, still_1to1, out)
                return out
        result_list: list[OpSpec] = []
        one_to_one = True
        for op in ops:
            items = self._expand_one(op, PlannedRecipe)
            if len(items) != 1:
                one_to_one = False
            result_list.extend(items)
        out = tuple(result_list)
        if is_tup:
            if TYPE_CHECKING:
                assert isinstance(ops, tuple)
                cached_ops: tuple[OpSpec, ...] = ops
            else:
                cached_ops = ops
            self._prev_expand = (cached_ops, one_to_one, out)
        return out

    @staticmethod
    def _mapping_factories() -> dict[str, _RecipeFactory]:
        """Return pure L2 infrastructure constructors for declarative bindings."""
        from mindie_agent.sim.prediction.collectives.ring_pairwise import (
            OneShotCollective,
            PairwiseCollective,
            RingCollective,
        )

        # Forward wire keywords as supplied so each constructor keeps its defaults
        # and argument validation.
        return {
            "transfer": partial(TransferRecipe),
            "recurrent_scan": partial(RecurrentScan),
            "ring_collective": partial(RingCollective),
            "pairwise_collective": partial(PairwiseCollective),
            "oneshot_collective": partial(OneShotCollective),
        }

    @classmethod
    def declared_entries(
        cls, raw: Mapping[str, JsonValue], *, extra_factories: Mapping[str, _RecipeFactory] | None = None,
    ) -> tuple[dict[str, RecipeBinding], dict[str, RecipeBinding], dict[str, RecipeBinding]]:
        factories: dict[str, _RecipeFactory] = {
            **cls._mapping_factories(), **(extra_factories or {}),
        }
        leaf_names = frozenset({
            "tiled_pointwise", "aiv_tensor_copy", "staged_gqa_decode", "staged_gqa_prefill",
            "indexed_attention_pipeline", "indexed_attention_packed_int8",
            "batch_prefix_attention", "batch_prefix_indexer", "recurrent_vector",
        })

        def entries(section: str) -> dict[str, RecipeBinding]:
            rows = raw.get(section, {})
            if not isinstance(rows, Mapping):
                raise ModelingError(f"program_section_requires_mapping:{section}")
            bindings: dict[str, RecipeBinding] = {}
            for name in rows:
                row = rows[name]
                if not isinstance(row, Mapping):
                    raise ModelingError(f"program_binding_requires_mapping:{section}:{name}")
                kind = row.get("kind")
                if not isinstance(kind, str):
                    raise ModelingError(f"program_kind_required:{section}:{name}")
                if kind in leaf_names:
                    continue
                if kind in factories:
                    fields = {k: v for k, v in row.items() if k != "kind"}
                    bindings[name] = factories[kind](**fields)
                else:
                    raise ModelingError(f"program_kind_unregistered:{section}:{name}:{kind}")
            return bindings

        return entries("recipes"), entries("families"), entries("programs")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ExecutionPrograms:
        recipes, families, programs = cls.declared_entries(raw)
        return cls(recipes, families=families, programs=programs)


# Retained import name for callers that construct their own scheduler programs.


class HostStaging:
    """CPU lookup, host-vector decode and H2D transfer over qualified work keys."""

    def lower(self, context: RecipeContext) -> KernelProgram:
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
    if TYPE_CHECKING:
        assert context.op is not None
    execution = context.op.execution
    recurrent, attention, token_work = execution.recurrent, execution.attention, execution.token_work
    if not (recurrent.chunks.present and recurrent.chunk.present and token_work.tokens.present
            and attention.heads.present):
        raise ModelingError("recurrent_scan_geometry_missing")
    count = recurrent.chunks.value
    chunk = recurrent.chunk.value
    tokens = token_work.tokens.value
    heads = attention.heads.value
    has_sequences = bool(attention.sequence_tokens)
    seq_lens = tuple(length for length in attention.sequence_tokens if length > 0)
    vector_ops = recurrent.chunk_vector_ops.value_or(0.0)
    if count < 0 or chunk < 1 or tokens < 0 or heads < 1:
        raise ModelingError("recurrent_scan_geometry_invalid")
    if has_sequences:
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
    return _ScanGeometry(count, chunk, tokens, heads, vector_ops, valid_counts)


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
        distinct = tuple(dict.fromkeys(geometry.chunk_valid_counts, False))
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
        distinct = tuple(dict.fromkeys(geometry.chunk_valid_counts, False))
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


@dataclass(frozen=True, slots=True)
class ControlSyncRecipe:
    """Declared event/barrier/state-publication mechanism with no payload."""

    mechanism: str = "control_sync"

    def lower(self, context: RecipeContext) -> KernelProgram:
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
            if TYPE_CHECKING:
                assert context.op is not None
            family = context.op.family
            recipe = context.op.recipe if isinstance(context.op, OpSpec) else ""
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


CONTROL = ControlSyncRecipe()

COLLECTIVE_FAMILIES = frozenset({
    "allgather", "allreduce", "alltoall", "alltoallv", "dcp_allgather",
    "reduce_scatter", "tp_allreduce", "engram_broadcast", "engram_ids", "p2p_send_recv",
})
CONTROL_FAMILIES = frozenset({
    "barrier", "event", "hccl_boundary", "token_commit",
    "state_publication", "state_publish", "tensor_view", "view",
})
TRANSFER_FAMILIES = frozenset({"cache_transfer", "kv_transfer", "offload", "pp_p2p", "transfer"})
