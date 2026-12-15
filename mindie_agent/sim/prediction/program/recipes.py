# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure L2 RecipeBook dispatch, call expansion, and host/recurrent recipes.

[Role] Canonical L2 ``ExecutionPrograms``, ``expand_call_logical``, ``HostStaging``, ``RecurrentScan``.
[Invariants] Explicit caller bindings override defaults; bounded caches; zero L3 ``operators``/``sharding`` imports.
[Timeouts & Locks] Caches bounded by ``_SELECT_CACHE_LIMIT``/``_EXPAND_CACHE_LIMIT``; no I/O.
[Side-Effect Policy] Pure recipe lookup, call expansion, and lowering.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard, overload, runtime_checkable

from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.physical_plan import FUSED_MOE_IMPLEMENTATIONS, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError

from .binding import Recipe, RecipeContext, TransferRecipe
from .implementation_audit import capture_segment_key
from .pipeline import PipelinePhase, PipelineTemplate, PipelineTemplateProgram
from .stages import KernelProgram, Stage

if TYPE_CHECKING:
    from ..mechanism import Geometry, PlannedRecipe

RecipeBinding: TypeAlias = "Recipe | PlannedRecipe"
_ProgramOp: TypeAlias = LogicalOpNode | PhysicalKernelOp
_RecentExpansion: TypeAlias = tuple[tuple[_ProgramOp, ...], bool, tuple[_ProgramOp, ...]]

class _RecipeFactory(Protocol):
    def __call__(self, **fields: JsonValue) -> RecipeBinding: ...

@runtime_checkable
class _LogicalPreparer(Protocol):
    def prepare_logical(self, op: LogicalOpNode, geometry: Geometry, /) -> tuple[LogicalOpNode, Recipe]: ...

@runtime_checkable
class _LogicalExpander(Protocol):
    @property
    def kernels_logical(self) -> Callable[[LogicalOpNode], Sequence[LogicalOpNode]] | None: ...


def _is_logical_preparer(recipe: RecipeBinding | None) -> TypeGuard[_LogicalPreparer]:
    return isinstance(recipe, _LogicalPreparer)


def _is_logical_expander(recipe: RecipeBinding | None) -> TypeGuard[_LogicalExpander]:
    return isinstance(recipe, _LogicalExpander)

def _is_op_tuple(ops: Iterable[_ProgramOp]) -> TypeGuard[tuple[_ProgramOp, ...]]:
    return ops.__class__ is tuple

_SELECT_CACHE_LIMIT = 4096
_EXPAND_CACHE_LIMIT = 16384
_FULL_CLASS = 0
_TAIL_CLASS = 1
_STATE_SLOTS = 1
_OUTPUT_ORDINAL = 0
_PANEL_SLOT = 0
_MEGAMOE_NATIVE_KIND = Slot.of(SymbolName("MegaMoe"))


def _op_family(op: _ProgramOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        return op.family
    sem = op.execution.lowering.semantic_family
    return sem.value.value if sem.present else op.semantic_kind


def _is_megamoe_op(op: _ProgramOp) -> bool:
    if isinstance(op, PhysicalKernelOp):
        return op.fused_expert_geometry.present or op.abi_binding.implementation_id in FUSED_MOE_IMPLEMENTATIONS
    return (
        op.execution.moe.megamoe_geometry.present
        or op.execution.lowering.native_kind == _MEGAMOE_NATIVE_KIND
        or op.execution.lowering.implementation.value_or("") in FUSED_MOE_IMPLEMENTATIONS
    )


def _typed_lowering_keys(op: LogicalOpNode) -> tuple[str, ...]:
    low = op.execution.lowering
    return tuple(k for k in (
        low.kernel.value.value if low.kernel.present else "",
        low.implementation.value_or(""),
        low.native_kind.value.value if low.native_kind.present else "",
        low.aclnn_symbol.value.value if low.aclnn_symbol.present else "",
        low.abi_id.value_or(""),
    ) if k)


def _binding_keys(op: _ProgramOp) -> tuple[str, ...]:
    if isinstance(op, PhysicalKernelOp):
        abi = op.abi_binding
        return tuple(k for k in (abi.implementation_id, abi.abi_id, abi.aclnn_symbol, op.occurrence_key[3]) if k)
    return (*_typed_lowering_keys(op), op.op_id)


def _op_boundary_and_kind(op: _ProgramOp) -> tuple[str, str]:
    if isinstance(op, PhysicalKernelOp):
        return "", ""
    return op.source_boundary, op.execution.lowering.program_kind.text_or("")


def _op_binding_label(op: _ProgramOp) -> str:
    if isinstance(op, PhysicalKernelOp):
        abi = op.abi_binding
        return abi.implementation_id or abi.abi_id or abi.aclnn_symbol or op.family
    keys = _typed_lowering_keys(op)
    return keys[0] if keys else _op_family(op)


def _inherit_call_lowering(src: OpLoweringContract, dst: OpLoweringContract) -> OpLoweringContract:
    return replace(
        dst,
        native_call=src.native_call if src.native_call.present else dst.native_call,
        structure_block=src.structure_block if src.structure_block.present else dst.structure_block,
        structure_role=src.structure_role if src.structure_role.present else dst.structure_role,
    )


def _call_capture(
    src_cap: PhysicalCaptureDeclaration | None, layer: int, src_seg: Slot[CaptureSegmentKey],
    child_cap: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT, *, join: bool = False,
) -> Slot[PhysicalCaptureDeclaration]:
    if src_cap is None and not child_cap.present and not src_seg.present:
        return child_cap
    base = PhysicalCaptureDeclaration() if join or not child_cap.present else child_cap.value
    src = src_cap or PhysicalCaptureDeclaration()
    return Slot.of(replace(
        base, layer=Slot.of(layer),
        segment=src_seg if join or not base.segment.present else base.segment,
        segment_ordinal=src.segment_ordinal if join else base.segment_ordinal,
        graph_captured=src.graph_captured if join or not base.graph_captured.present else base.graph_captured,
        mode=src.mode if join or not base.mode.present else base.mode,
        graph_replay_scope=src.graph_replay_scope if join or not base.graph_replay_scope.present else base.graph_replay_scope,
    ))


def _remap_id(ids: Mapping[str, str], dep: str) -> str:
    if dep in ids:
        return ids[dep]
    return dep


def _remap_ports(ports: OpPortContract, ids: Mapping[str, str]) -> OpPortContract:
    if not ports.input_bindings.present:
        return ports
    return replace(ports, input_bindings=Slot.of(tuple(
        PortBindingRecord(NodeId(_remap_id(ids, b.producer.value)), b.port) for b in ports.input_bindings.value
    )))


def _call_meta(
    op: LogicalOpNode, children: Sequence[LogicalOpNode],
) -> tuple[dict[str, str], Slot[CaptureSegmentKey], PhysicalCaptureDeclaration | None, OpLoweringContract, OpLoweringContract]:
    ids, seg, src_low = {c.op_id: f"{op.op_id}/{c.op_id}" for c in children}, capture_segment_key(op), op.execution.lowering
    return (ids, Slot.of(seg) if seg is not None else EMPTY_SLOT, op.capture.value if op.capture.present else None, src_low,
            OpLoweringContract(structure_block=src_low.structure_block, structure_role=src_low.structure_role))


def expand_call_logical(
    node: LogicalOpNode, kernels: Callable[[LogicalOpNode], Sequence[LogicalOpNode]],
) -> tuple[LogicalOpNode, ...]:
    """Expand one call-boundary ``LogicalOpNode`` into child kernel nodes plus join barrier."""
    children = tuple(kernels(node))
    ids, src_seg, src_cap, src_low, join_low = _call_meta(node, children)
    expanded = tuple(replace(
        c, op_id=ids[c.op_id],
        data_deps=tuple(dict.fromkeys((*node.data_deps, *(_remap_id(ids, d) for d in c.data_deps)), False)),
        control_deps=tuple(dict.fromkeys((*node.control_deps, *(_remap_id(ids, d) for d in c.control_deps)), False)),
        input_producers=tuple((i, _remap_id(ids, p), port) for i, p, port in c.input_producers),
        stage=node.stage, layer_idx=node.layer_idx, requests=node.requests, role=node.role, stream=c.stream or node.stream,
        ports=_remap_ports(c.ports, ids), execution=replace(c.execution, lowering=_inherit_call_lowering(src_low, c.execution.lowering)),
        capture=_call_capture(src_cap, node.layer_idx, src_seg, c.capture),
    ) for c in children)
    consumed = {d for c in children for d in (*c.data_deps, *c.control_deps)}
    terminal = tuple(ids[c.op_id] for c in children if c.op_id not in consumed)
    return (*expanded, LogicalOpNode(
        op_id=node.op_id, semantic_kind="barrier", layer_idx=node.layer_idx, role=node.role, logical_inputs=(),
        logical_outputs=node.logical_outputs, data_deps=terminal or node.data_deps, control_deps=() if terminal else node.control_deps,
        quant_role="barrier", execution=OpExecutionContract(lowering=join_low),
        capture=_call_capture(src_cap, node.layer_idx, src_seg, join=True), stage=node.stage, requests=node.requests, stream=node.stream,
    ))


HUB_BOUND_OPERATOR_FAMILIES = frozenset({
    "attention", "gqa", "mla", "paged_mla", "flash_mla", "compressed_attention", "indexed_attention", "qf", "mla_prolog", "sparse_indexer", "indexer",
    "index_pool", "dcp_logsumexp_attention_update", "attention_merge", "attention_residual", "attn_res_prefix", "activation", "add", "add_rmsnorm",
    "add_rmsnorm_quant", "cache_store", "candidate_blocks", "cast", "conv1d", "copy", "elementwise", "embedding", "engram_apply", "engram_gather",
    "engram_query", "fill", "geglu", "gdn_gating", "hbm_load", "histogram", "indexer_quant_cache", "kv_cache_write", "kv_cast", "kv_compress",
    "kv_compress_epilog", "layernorm", "mhc", "mul", "pad", "quantize", "relu", "rmsnorm", "rmsnorm_quant", "rotary", "routing", "sigmoid", "silu",
    "state_gather", "state_transfer", "sampling", "acceptance", "confidence", "situ", "softmax", "softplus", "swiglu", "tensor_copy", "tensor_fill",
    "tensor_materialization", "tensor_select", "state_scatter", "topk", "vector", "zero_fill", "causal_conv", "recurrent_vector",
    "linear_attention", "recurrent_scan", "recurrent_local", "recurrent_output", "triangular_solve", "gdn", "gdn_prepare", "gdn_state", "gdn_output",
    "kda", "moe_routing", "moe_transport", "mc2_protocol", "megamoe", "sharedkv", "triton", "diffusion", "norm_rope_concat", "native_fusion",
    "short_convolution", "causal_conv1d_fn", "moe_init_routing", "moe_group_list", "dequant_swiglu_quant",
})


def uses_leaf_program(op: _ProgramOp) -> bool:
    if isinstance(op, LogicalOpNode) and op.semantic_kind in HUB_BOUND_OPERATOR_FAMILIES:
        return True
    return _op_family(op) in HUB_BOUND_OPERATOR_FAMILIES or _is_megamoe_op(op)


class ExecutionPrograms:
    """Explicit implementation bindings; L3 operator catalogs inject defaults downward."""

    def __init__(
        self, recipes: Mapping[str, RecipeBinding] | None = None, *,
        families: Mapping[str, RecipeBinding] | None = None, default: RecipeBinding | None = None,
        programs: Mapping[str, RecipeBinding] | None = None,
        default_recipes: Mapping[str, RecipeBinding] | None = None,
        default_families: Mapping[str, RecipeBinding] | None = None,
        default_programs: Mapping[str, RecipeBinding] | None = None,
    ) -> None:
        self._explicit_recipes = self._caller_recipes = frozenset(recipes or {})
        self._caller_programs, self._explicit_families = frozenset(programs or {}), frozenset(families or {})
        self.recipes: dict[str, RecipeBinding] = {**(default_recipes or {}), **(recipes or {})}
        self.families: dict[str, RecipeBinding] = {
            "recurrent_scan": RecurrentScan(), "engram_rh2d": HostStaging(),
            **(default_families or {}), **(families or {}),
        }
        self.programs: dict[str, RecipeBinding] = {**(default_programs or {}), **(programs or {})}
        self.default = default
        self._select_id_cache: dict[int, tuple[_ProgramOp, RecipeBinding]] = {}
        self._expand_id_cache: dict[int, tuple[_ProgramOp, tuple[_ProgramOp, ...]]] = {}
        self._prev_expand: _RecentExpansion | None = None

    def _lookup_recipe(self, op: _ProgramOp) -> RecipeBinding | None:
        return next((r for k in _binding_keys(op) if k and (r := self.recipes.get(k)) is not None), None) if self.recipes else None

    def select(self, op: _ProgramOp) -> RecipeBinding:
        if (hit := self._select_id_cache.get(id(op))) is not None and hit[0] is op:
            return hit[1]
        recipe = self._lookup_recipe(op)
        boundary, pk = _op_boundary_and_kind(op)
        if boundary:
            if not isinstance(op, LogicalOpNode) or recipe is None:
                raise ModelingError(f"source_plan_binding_required:{_op_binding_label(op)}")
            # Inspect the optional hooks without narrowing the cached binding to a hook protocol.
            hooks = recipe
            if _is_logical_expander(hooks):
                has_k = hooks.kernels_logical is not None
            elif _is_logical_preparer(hooks):
                has_k = False
            else:
                raise ModelingError(f"source_plan_binding_required:{_op_binding_label(op)}")
            if boundary == "call" and not has_k:
                raise ModelingError(f"source_kernel_expansion_required:{_op_binding_label(op)}")
        elif recipe is None:
            fam_recipe = self.families.get(_op_family(op)) or (
                self.families.get(op.semantic_kind) if isinstance(op, LogicalOpNode) else None
            )
            found = self.programs[pk] if pk in self._caller_programs else (fam_recipe or self.programs.get(pk))
            recipe = found if found is not None else self.default
            if recipe is None:
                raise ModelingError(f"unmodeled_operator_mechanism:{_op_family(op)}:{_op_binding_label(op)}")
        if len(self._select_id_cache) >= _SELECT_CACHE_LIMIT:
            self._select_id_cache.clear()
        self._select_id_cache[id(op)] = (op, recipe)
        return recipe

    @overload
    def prepare(self, op: LogicalOpNode, geometry: Geometry) -> tuple[LogicalOpNode, Recipe]: ...
    @overload
    def prepare(self, op: PhysicalKernelOp, geometry: Geometry) -> tuple[PhysicalKernelOp, Recipe]: ...

    def prepare(self, op: _ProgramOp, geometry: Geometry) -> tuple[_ProgramOp, Recipe]:
        recipe = self.select(op)
        if isinstance(op, PhysicalKernelOp):
            return op, recipe
        if op.source_boundary == "call":
            raise ModelingError(f"source_call_requires_kernel_expansion:{_op_binding_label(op)}")
        return recipe.prepare_logical(op, geometry) if _is_logical_preparer(recipe) else (op, recipe)

    def _expand_one(self, op: _ProgramOp) -> tuple[_ProgramOp, ...]:
        boundary = "kernel" if isinstance(op, PhysicalKernelOp) else op.source_boundary
        if uses_leaf_program(op) and boundary != "call" and self._lookup_recipe(op) is None:
            return (op,)
        if (hit := self._expand_id_cache.get(id(op))) is not None and hit[0] is op:
            return hit[1]
        recipe = self._lookup_recipe(op)
        if isinstance(op, LogicalOpNode):
            lk = recipe.kernels_logical if _is_logical_expander(recipe) else None
            if boundary == "call" and lk is None:
                raise ModelingError(f"source_kernel_expansion_required:{_op_binding_label(op)}")
            items: tuple[_ProgramOp, ...] = expand_call_logical(op, lk) if (lk is not None and boundary != "kernel") else (op,)
        else:
            items = (op,)
        if len(self._expand_id_cache) >= _EXPAND_CACHE_LIMIT:
            self._expand_id_cache.clear()
        self._expand_id_cache[id(op)] = (op, items)
        return items

    @overload
    def expand(self, ops: Iterable[LogicalOpNode]) -> tuple[LogicalOpNode, ...]: ...
    @overload
    def expand(self, ops: Iterable[PhysicalKernelOp]) -> tuple[PhysicalKernelOp, ...]: ...

    def expand(self, ops: Iterable[_ProgramOp]) -> tuple[_ProgramOp, ...]:
        if _is_op_tuple(ops) and self._prev_expand is not None:
            p_ops, p_1to1, p_res = self._prev_expand
            if ops is p_ops:
                return p_res
            if p_1to1 and len(ops) == len(p_ops):
                diff: list[_ProgramOp] | None = None
                one_to_one = True
                for i, (op, pop) in enumerate(zip(ops, p_ops, strict=True)):
                    if op is pop:
                        if diff is not None:
                            diff.append(p_res[i])
                        continue
                    diff = list(p_res[:i]) if diff is None else diff
                    items = self._expand_one(op)
                    one_to_one = one_to_one and len(items) == 1
                    diff.extend(items)
                out = p_res if diff is None else tuple(diff)
                self._prev_expand = (ops, True if diff is None else one_to_one, out)
                return out
        chunks = [self._expand_one(op) for op in ops]
        out = tuple(item for chunk in chunks for item in chunk)
        if _is_op_tuple(ops):
            self._prev_expand = (ops, all(len(c) == 1 for c in chunks), out)
        return out

    @staticmethod
    def _mapping_factories() -> dict[str, _RecipeFactory]:
        """Return pure L2 infrastructure constructors for declarative bindings."""
        from mindie_agent.sim.prediction.collectives.ring_pairwise import (
            OneShotCollective,
            PairwiseCollective,
            RingCollective,
        )
        return {"transfer": partial(TransferRecipe), "recurrent_scan": partial(RecurrentScan),
                "ring_collective": partial(RingCollective), "pairwise_collective": partial(PairwiseCollective),
                "oneshot_collective": partial(OneShotCollective)}

    @classmethod
    def declared_entries(
        cls, raw: Mapping[str, JsonValue], *, extra_factories: Mapping[str, _RecipeFactory] | None = None,
    ) -> tuple[dict[str, RecipeBinding], dict[str, RecipeBinding], dict[str, RecipeBinding]]:
        factories: dict[str, _RecipeFactory] = {**cls._mapping_factories(), **(extra_factories or {})}
        leaf_names = frozenset({
            "tiled_pointwise", "aiv_tensor_copy", "staged_gqa_decode", "staged_gqa_prefill", "indexed_attention_pipeline",
            "indexed_attention_packed_int8", "batch_prefix_attention", "batch_prefix_indexer", "recurrent_vector",
        })

        def entries(section: str) -> dict[str, RecipeBinding]:
            if not isinstance(rows := raw.get(section, {}), Mapping):
                raise ModelingError(f"program_section_requires_mapping:{section}")
            bindings: dict[str, RecipeBinding] = {}
            for name, row in rows.items():
                if not isinstance(row, Mapping):
                    raise ModelingError(f"program_binding_requires_mapping:{section}:{name}")
                if not isinstance(kind := row.get("kind"), str):
                    raise ModelingError(f"program_kind_required:{section}:{name}")
                if kind not in leaf_names:
                    if kind not in factories:
                        raise ModelingError(f"program_kind_unregistered:{section}:{name}:{kind}")
                    bindings[name] = factories[kind](**{k: v for k, v in row.items() if k != "kind"})
            return bindings

        return entries("recipes"), entries("families"), entries("programs")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, JsonValue]) -> ExecutionPrograms:
        recipes, families, programs = cls.declared_entries(raw)
        return cls(recipes, families=families, programs=programs)


class HostStaging:
    """CPU lookup, host-vector decode and H2D transfer over qualified work keys."""

    def lower(self, context: RecipeContext) -> KernelProgram:
        names, work, roles = context.resource_names, dict(context.work), ("host_memory", "host_vector", "h2d")
        if any(r not in names for r in roles):
            raise ModelingError("host_staging_requires_host_memory_host_vector_h2d_rates")
        if any(names[r] not in work for r in roles):
            raise ModelingError("host_staging_requires_bound_host_and_h2d_work")
        return KernelProgram((Stage("lookup", {names["host_memory"]: work.pop(names["host_memory"])}),
                              Stage("decode", {names["host_vector"]: work.pop(names["host_vector"])}, after=("lookup",)),
                              Stage("transfer", work, after=("decode",))), context.minimum_ms)


@dataclass(frozen=True, slots=True)
class _ScanGeometry:
    count: int
    chunk: int
    tokens: int
    heads: int
    chunk_vector_ops: float
    chunk_valid_counts: tuple[int, ...] = ()


def _chunk_valid_counts(seq_lens: tuple[int, ...], chunk: int) -> tuple[int, ...]:
    return tuple(sorted((min(chunk, q - off) for q in seq_lens for off in range(0, q, chunk)), reverse=True))


def _scan_geometry(context: RecipeContext) -> _ScanGeometry:
    if (op := context.op) is None:
        raise ModelingError("recurrent_scan_geometry_missing")
    if isinstance(op, PhysicalKernelOp):
        spec = op.spec
        if not isinstance(spec, RecurrentKernelSpec) or not (spec.gdn.present or spec.kda.present):
            raise ModelingError("recurrent_scan_geometry_missing")
        chunk, heads = (spec.gdn.value.chunk_size, spec.gdn.value.hv) if spec.gdn.present else (spec.kda.value.chunk_size, spec.kda.value.heads)
        if chunk < 1 or heads < 1:
            raise ModelingError("recurrent_scan_geometry_invalid")
        seq_lens = tuple(n for n in spec.lengths if n > 0)
        valid = _chunk_valid_counts(seq_lens, chunk)
        return _ScanGeometry(len(valid), chunk, sum(seq_lens), heads, 0.0, valid)
    rec, attn, tw = op.execution.recurrent, op.execution.attention, op.execution.token_work
    if not (rec.chunks.present and rec.chunk.present and tw.tokens.present and attn.heads.present):
        raise ModelingError("recurrent_scan_geometry_missing")
    count, chunk, tokens, heads = rec.chunks.value, rec.chunk.value, tw.tokens.value, attn.heads.value
    if count < 0 or chunk < 1 or tokens < 0 or heads < 1:
        raise ModelingError("recurrent_scan_geometry_invalid")
    if attn.sequence_tokens:
        seq_lens = tuple(n for n in attn.sequence_tokens if n > 0)
        valid = _chunk_valid_counts(seq_lens, chunk)
        if sum(seq_lens) != tokens or count != len(valid):
            raise ModelingError("recurrent_scan_chunk_count_mismatch")
    elif count != (((tokens + chunk - 1) // chunk) if tokens else 0):
        raise ModelingError("recurrent_scan_chunk_count_mismatch")
    else:
        valid = ()
    return _ScanGeometry(count, chunk, tokens, heads, rec.chunk_vector_ops.value_or(0.0), valid)


def _scan_tile_stages(context: RecipeContext, geometry: _ScanGeometry, valid: int) -> tuple[Stage, ...]:
    matrix, vector = context.resource_names["cube"], context.resource_names["vector"]
    cap = {matrix: min(1, geometry.heads / context.core_count) * context.rates[matrix]}
    frac = float(valid) / float(geometry.tokens) if geometry.tokens else 0.0
    work = {k: (a * frac if k == matrix else (
        geometry.chunk_vector_ops / geometry.count + (a - geometry.chunk_vector_ops) * frac
        if k == vector and 0 < geometry.chunk_vector_ops <= a else (a * frac if k == vector else a / geometry.count)
    )) for k, a in context.work.items()}
    half = work.get(matrix, 0) * 0.5
    last = {**work, matrix: half}
    return (Stage("c1", {matrix: half}, caps=cap), Stage("delta", {vector: last.pop(vector, 0)}, after=("c1",)),
            Stage("c2_update", last, after=("delta",), caps=cap))


def _recurrent_scan_classes(context: RecipeContext, geometry: _ScanGeometry) -> tuple[PipelinePhase, ...]:
    if geometry.count <= 0:
        return ()
    if geometry.chunk_valid_counts:
        return tuple(
            PipelinePhase("recurrent_full" if i == 0 else f"recurrent_tail_{v}", _scan_tile_stages(context, geometry, v), 1)
            for i, v in enumerate(dict.fromkeys(geometry.chunk_valid_counts, False))
        )
    full = PipelinePhase("recurrent_full", _scan_tile_stages(context, geometry, min(geometry.chunk, geometry.tokens)), 1)
    tail = geometry.tokens - (geometry.count - 1) * geometry.chunk
    return (full, PipelinePhase("recurrent_tail", _scan_tile_stages(context, geometry, tail), 1)) if 0 < tail < geometry.chunk else (full,)


def lower_recurrent_scan(context: RecipeContext) -> PipelineTemplateProgram:
    """Construct the indexed finite recurrent template in O(1) work."""
    geometry = _scan_geometry(context)
    phases = _recurrent_scan_classes(context, geometry)
    total, full_count = geometry.count, (geometry.count - 1 if len(phases) > 1 else geometry.count)
    per_index: tuple[tuple[int, int], ...] | None = None
    if geometry.chunk_valid_counts:
        ends, running = {}, 0
        for idx, val in enumerate(dict.fromkeys(geometry.chunk_valid_counts, False)):
            running += geometry.chunk_valid_counts.count(val)
            ends[val] = (idx, running)
        per_index = tuple(ends[val] for val in geometry.chunk_valid_counts)

    def index_of(index: int) -> tuple[int, int, int, int, int]:
        if index < 0 or index >= total:
            raise ModelingError(f"recurrent_template_index_out_of_range:{index}")
        cls_id, end = per_index[index] if per_index is not None else (
            (_TAIL_CLASS, total) if (len(phases) > 1 and index >= full_count) else (_FULL_CLASS, full_count)
        )
        return (cls_id, end, _OUTPUT_ORDINAL, index, _PANEL_SLOT)

    return PipelineTemplateProgram(PipelineTemplate(
        owner=0, slots=_STATE_SLOTS, phases=phases, setup_ms=context.setup_ms, minimum_ms=context.minimum_ms,
        indexed_panels=total, index_of=index_of, tile_factory_calls=len(phases),
        phase_objects=len(phases), static_phase_classes=len(phases),
    ))


class RecurrentScan:
    """C1 -> vector delta -> C2 -> state update for each dependent chunk."""

    def lower(self, context: RecipeContext) -> PipelineTemplateProgram:
        return lower_recurrent_scan(context)


@dataclass(frozen=True, slots=True)
class ControlSyncRecipe:
    """Declared event/barrier/state-publication mechanism with no payload."""

    mechanism: str = "control_sync"

    def lower(self, context: RecipeContext) -> KernelProgram:
        control: dict[str, float] = {}
        payload: dict[str, float] = {}
        for name, value in {**dict(context.native_work or {}), **dict(context.work or {})}.items():
            if (amount := float(value)) > 0.0:
                (control if str(name).startswith(("host", "scheduler@")) else payload)[str(name)] = amount
        if payload:
            fam, lbl = (_op_family(context.op), _op_binding_label(context.op)) if context.op is not None else ("", "")
            items = ",".join(f"{name}={value:.6g}" for name, value in sorted(payload.items()))
            raise ModelingError(f"unmodeled_operator_mechanism:{fam}:{lbl}:{items}")
        latency = float(max(control.values())) if control else 0.0
        return KernelProgram((Stage("arrive", keep_empty=True), Stage(
            "publish", after=("arrive",), latency=latency, keep_empty=latency <= 0.0,
        )), minimum_ms=context.minimum_ms)


CONTROL = ControlSyncRecipe()
COLLECTIVE_FAMILIES = frozenset({
    "allgather", "allreduce", "alltoall", "alltoallv", "dcp_allgather", "reduce_scatter", "tp_allreduce", "engram_broadcast", "engram_ids", "p2p_send_recv",
})
CONTROL_FAMILIES = frozenset({"barrier", "event", "hccl_boundary", "token_commit", "state_publication", "state_publish", "tensor_view", "view"})
TRANSFER_FAMILIES = frozenset({"cache_transfer", "kv_transfer", "offload", "pp_p2p", "transfer"})
