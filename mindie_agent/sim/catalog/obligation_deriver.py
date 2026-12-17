# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Derive the step's source obligations from catalog facts and a declared boundary."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType
from typing import Protocol, TypeAlias

from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    LayerQuantBinding,
    LogicalSourceBinding,
    ResolvedCheckpointQuant,
    canonical_sha256,
)
from mindie_agent.sim.ir.conservation import (
    CutTensorContract,
    DirectedInputBinding,
    FullComponentStepBoundary,
    LayerSliceBoundary,
    NodeId,
    ObligationKind,
    ObligationScope,
    PortName,
    PublishedExitObligation,
    SourceKind,
    SourceObligationEntry,
    SourceObligationLedger,
    StateTransitionObligation,
    StepBoundary,
    StepBoundaryContract,
    StepComponent,
    SyntheticMicroGraphBoundary,
    derive_source_obligation_ledger,
    logical_state_planes,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalPublishedOutput,
    LogicalStateEffect,
    StateObligationPlane,
    call_exit_id,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec, LayerSequence, QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.scenario_contracts import ScenarioContract
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import IterationPlan

from .cache_components import layer_stage_map
from .checkpoint_reader import CheckpointManifest as CheckpointManifest
from .checkpoint_reader import bits_per_elem
from .draft_geometry import draft_layer_plans
from .draft_spec import draft_compatible_with_spec_method, optional_draft_spec
from .draft_weights import draft_terms
from .expert_slots import POLICY_EXPLICIT
from .fleet import CatalogReductionInventory, CatalogReductionReceipt, _bind_reduced_word
from .loading import normalize_model
from .media import media_geometry
from .parameter_obligations import (
    CatalogRoutedOccurrence,
    ExpertPlacement,
    ParameterObligation,
    ParameterSite,
    catalog_parameter_obligations,
    contiguous_map,
    expert_placements,
    manifest_parameter_obligations,
    native_layer_id,
    parameter_consumer_layer,
    parameter_consumer_roles,
    target_parameter_is_active,
    verify_reduced_routing,
)
from .parameter_obligations import (
    ExpertRoute as ExpertRoute,
)
from .state_obligations import (
    DraftCall,
    StateGeometry,
    bind_state_effects,
    draft_schedule,
    draft_state_geometry,
    scheduled_call_outputs,
    state_measures,
    state_operands,
    state_reader_planes,
    state_transition,
)
from .subgraph_obligations import (
    bind_implicit_weight_scale_declaration as bind_implicit_weight_scale_declaration,
)
from .subgraph_obligations import derive_subgraph_demand_ledger as derive_subgraph_demand_ledger
from .subgraph_obligations import resolve_hidden_exit_publication, select_component_exit_publication
from .weight_terms import WeightTerm
from .weights import engram_table_terms, stage_weight_terms, vision_weight_terms

_DEFAULT_GDN_PREFILL_CHUNK_SIZE = 64


def _consumers_for(consumers_by_id: Mapping[str, tuple[LogicalOpNode, ...]], op_id: str) -> tuple[LogicalOpNode, ...]:
    found = consumers_by_id.get(op_id)
    return () if found is None else found


def _fused_projection_roles(
    node: LogicalOpNode, consumers_by_id: Mapping[str, tuple[LogicalOpNode, ...]],
) -> tuple[str, ...]:
    nk = node.execution.lowering.native_kind.value.value if node.execution.lowering.native_kind.present else ""
    if node.semantic_kind == "key_pool" or nk == "KeyPool":
        return ("indexer_k_norm", "indexer_k_norm_bias")
    if node.semantic_kind != "gemm":
        return ()
    cons = _consumers_for(consumers_by_id, node.op_id)
    has_view_to_norm = any(
        c.semantic_kind == "view"
        and any(cc.semantic_kind in {"rmsnorm", "rmsnorm_quant", "add_rmsnorm"} for cc in _consumers_for(consumers_by_id, c.op_id))
        for c in cons
    )
    has_kv_consumer = any(
        c.semantic_kind in {"rmsnorm", "rmsnorm_quant", "cache_store", "mla_prolog"}
        or (c.semantic_kind == "view" and any(cc.semantic_kind in {"rotary", "cache_store"} for cc in _consumers_for(consumers_by_id, c.op_id)))
        for c in cons
    )
    if has_view_to_norm and has_kv_consumer:
        return ("q_a", "kv_a")
    has_ln = any(c.semantic_kind == "layernorm" for c in cons)
    has_view_to_indexer = any(
        c.semantic_kind == "view" and any(cc.semantic_kind == "indexer" for cc in _consumers_for(consumers_by_id, c.op_id))
        for c in cons
    )
    if has_ln or has_view_to_indexer:
        return ("indexer_wk", "indexer_weights")
    return ()


class CheckpointManifestInput(Protocol):
    """Read-only manifest carrier implemented by `Slot[CheckpointManifest]`."""

    @property
    def entries(self) -> tuple[CheckpointManifest, ...]: ...


QuantHeader: TypeAlias = QuantSpec | ResolvedCheckpointQuant | CheckpointManifest | CheckpointManifestInput
Boundary: TypeAlias = StepBoundary | StepBoundaryContract


class StepEnvironmentFacts(Protocol):
    """Structural view of resolved step facts, usable directly at the origin spine."""

    @property
    def scenario(self) -> ScenarioContract: ...

    @property
    def checkpoint_quant(self) -> ResolvedCheckpointQuant: ...

    @property
    def feature_plan(self) -> ResolvedFeaturePlan: ...


@dataclass(frozen=True, slots=True)
class ObligationDerivationContext:
    """Deployment and routing facts for a source-boundary invocation.

    Without observed routes the checkpoint's eligible expert domain is used.
    Exact sparse invocations provide ordered logical IDs and, for observed EPLB,
    the actual physical slot IDs. Layer coordinates in routes are execution IDs.
    Materialized serving steps sample only the final logit row of each prefill request.
    Denoise views include one sequence per classifier-free guidance branch.
    The request's expansion factor is independent of CFG or sequence sharding.
    """

    parallel: ParallelSpec = ParallelSpec()
    runtime: Slot[Software] = EMPTY_SLOT
    expert_routes: tuple[ExpertRoute, ...] = ()
    draft: Slot[DraftSpec] = EMPTY_SLOT
    folded_mqsmla: bool = False
    cache_block_tokens: Slot[int] = EMPTY_SLOT
    sample_prefill_logits: bool = False
    gdn_prefill_chunk_size: int = _DEFAULT_GDN_PREFILL_CHUNK_SIZE
    iterations: tuple[tuple[int, IterationPlan], ...] = ()
    denoise_cfg_scale: int = 1

    def __post_init__(self) -> None:
        if self.runtime.present and self.runtime.value.parallel != self.parallel:
            raise ModelingError("source_runtime_parallel_mismatch")
        if self.cache_block_tokens.present and self.cache_block_tokens.value <= 0:
            raise ModelingError("source_cache_block_size_invalid")
        if type(self.denoise_cfg_scale) is not int or self.denoise_cfg_scale < 1:
            raise ModelingError("source_denoise_cfg_scale_invalid")
        route_keys = {(row.replica, row.exec_layer_idx) for row in self.expert_routes}
        if len(route_keys) != len(self.expert_routes) or any(row.replica >= self.parallel.dp for row in self.expert_routes):
            raise ModelingError("source_expert_route_coordinates_invalid")

    @classmethod
    def from_runtime(cls, runtime: Software) -> ObligationDerivationContext:
        chunk = runtime.attention_policy.get("recurrent_chunk", _DEFAULT_GDN_PREFILL_CHUNK_SIZE)
        if type(chunk) is not int or chunk <= 0:
            raise ModelingError("recurrent_chunk_must_be_positive")
        return cls(
            runtime.parallel, Slot.of(runtime),
            folded_mqsmla=False,
            gdn_prefill_chunk_size=chunk,
        )

    @classmethod
    def from_case(cls, case: Case) -> ObligationDerivationContext:
        return cls.from_runtime(case.runtime)


Environment: TypeAlias = ObligationDerivationContext | StepEnvironmentFacts | ParallelSpec | Software | Case | StepBoundary


@dataclass(frozen=True, slots=True)
class _Component:
    kind: StepComponent
    plans: tuple[LayerPlan, ...]
    stages: tuple[int, ...]
    weights: tuple[tuple[ParameterSite, Sequence[WeightTerm]], ...]
    width: int
    dtype: DTypeCode
    draft: Slot[DraftSpec] = EMPTY_SLOT


def _context(env: Environment) -> tuple[ObligationDerivationContext, Slot[ResolvedCheckpointQuant]]:
    match env:
        case ObligationDerivationContext():
            return env, EMPTY_SLOT
        case Case():
            return ObligationDerivationContext.from_case(env), EMPTY_SLOT
        case Software():
            return ObligationDerivationContext.from_runtime(env), EMPTY_SLOT
        case ParallelSpec():
            return ObligationDerivationContext(env), EMPTY_SLOT
        case StepBoundary():
            return ObligationDerivationContext(), EMPTY_SLOT
    quant = env.checkpoint_quant
    return ObligationDerivationContext(
        env.scenario.parallel.value_or(ParallelSpec()),
        folded_mqsmla=env.feature_plan.fusions.mqsmla_dsl_544_320,
        cache_block_tokens=Slot.of(quant.cache_state_abi.kv_block_size_tokens),
        gdn_prefill_chunk_size=env.feature_plan.fusions.gdn_prefill_chunk_size,
    ), Slot.of(quant)


def _dtype(raw: str) -> DTypeCode:
    key = raw.lower()
    if key == "bfloat16":
        return DTypeCode.BF16
    if key == "float16":
        return DTypeCode.FP16
    if key == "float32" or key == "hf32":
        return DTypeCode.FP32
    try:
        return DTypeCode(key)
    except ValueError as exc:
        raise ModelingError(f"source_stream_dtype_unrepresentable:{raw}") from exc


def _split_quant_header(
    header: QuantHeader,
) -> tuple[Slot[QuantSpec], Slot[ResolvedCheckpointQuant], Slot[CheckpointManifest]]:
    match header:
        case QuantSpec():
            return Slot.of(header), EMPTY_SLOT, EMPTY_SLOT
        case ResolvedCheckpointQuant():
            return EMPTY_SLOT, Slot.of(header), EMPTY_SLOT
        case CheckpointManifest():
            return header.quant, EMPTY_SLOT, Slot.of(header)
    manifest = Slot(header.entries)
    return manifest.value.quant if manifest.present else EMPTY_SLOT, EMPTY_SLOT, manifest


def _quant_inputs(
    model: ModelSpec, header: QuantHeader, env_quant: Slot[ResolvedCheckpointQuant],
) -> tuple[ModelSpec, str, Slot[CheckpointManifest], Slot[ResolvedCheckpointQuant]]:
    quant, resolved, manifest = _split_quant_header(header)
    if quant.present:
        model = replace(model, quant=quant, kv_dtype=quant.value.kv_dtype)
    if not resolved.present:
        resolved = env_quant
    checkpoint = model.checkpoint_repo_id or model.name
    if resolved.present:
        checkpoint = resolved.value.curated_checkpoint_id.value_or(resolved.value.model_id)
    if manifest.present:
        checkpoint = manifest.value.checkpoint_id
    return model, checkpoint, manifest, resolved


def _cache_model(model: ModelSpec, resolved: Slot[ResolvedCheckpointQuant]) -> ModelSpec:
    if not resolved.present:
        return model
    abi = resolved.value.cache_state_abi
    quant = model.quant.value
    kv_str = (
        "turboquant_4bit_nc"
        if abi.fa_quant_mode in {"turboquant_v4", "turboquant_sfa"}
        else abi.main_kv_dtype.value
    )
    index_str = abi.index_cache_dtype.value.value if abi.index_cache_dtype.present else quant.index_dtype
    index_scale_str = abi.index_scale_dtype.value.value if abi.index_scale_dtype.present else quant.index_scale_dtype
    cache_quant = replace(
        quant, kv_dtype=kv_str,
        index_dtype=index_str,
        index_scale_dtype=index_scale_str,
    )
    return replace(model, quant=Slot.of(cache_quant), kv_dtype=kv_str)


def _layer_groups(
    model: ModelSpec, ctx: ObligationDerivationContext, component: StepComponent, partition: tuple[int, ...],
) -> Iterator[tuple[ParameterSite, Sequence[WeightTerm]]]:
    engram_layers = (
        {term.name: table.layer_id
         for term, table in zip(engram_table_terms(model), model.engram.value.tables, strict=True)}
        if model.engram.present else {}
    )
    stage_by_layer = layer_stage_map(model, ctx.parallel, partition)
    active_layers = len(stage_by_layer)
    for stage, terms in enumerate(stage_weight_terms(
        model, ctx.parallel, include_vision=Slot.of(False), runtime=ctx.runtime, layer_partition=Slot.of(partition),
    )):
        grouped: dict[Slot[int], list[WeightTerm]] = {}
        for term in terms:
            engram_layer = engram_layers.get(term.name)
            if engram_layer is not None:
                if 0 <= engram_layer < active_layers and stage_by_layer[engram_layer] == stage:
                    grouped.setdefault(Slot.of(engram_layer), []).append(term)
                continue
            layer = term.parameter_instance.partition(".")[0].removeprefix("l")
            if layer.isdecimal():
                if 0 <= (layer_id := int(layer)) < active_layers:
                    grouped.setdefault(Slot.of(layer_id), []).append(term)
                continue
            grouped.setdefault(EMPTY_SLOT, []).append(term)
        for exec_idx, group in grouped.items():
            if exec_idx.present:
                native = native_layer_id(model.layer_plans[exec_idx.value])
                prefix = "transformer.blocks" if component == "dit_backbone" else "model.layers"
                yield ParameterSite(stage, f"{prefix}.{native}", exec_idx, Slot.of(native)), group
            else:
                yield ParameterSite(stage, "transformer" if component == "dit_backbone" else "model"), group


def _draft_component(
    model: ModelSpec, ctx: ObligationDerivationContext, component: StepComponent, *, include_weights: bool,
) -> _Component:
    kind = "mtp" if component == "draft_mtp" else "eagle3"
    aux = model.auxiliary.value_or(AuxiliarySpec())
    default_kind = "dspark" if kind == "mtp" and not aux.mtp.present and aux.dspark.present else kind
    draft = ctx.draft.value if ctx.draft.present else optional_draft_spec(model, default_kind)
    if not draft_compatible_with_spec_method(draft, kind):
        raise ModelingError(f"source_draft_component_mismatch:{component}:{draft.kind}")
    draft.validate()
    view = replace(model, auxiliary=Slot.of(replace(aux, mtp=Slot.of(draft))))
    plans = draft_layer_plans(view, kind)
    stage = ctx.parallel.pp - 1
    groups: list[tuple[ParameterSite, Sequence[WeightTerm]]] = []
    if include_weights:
        shared = draft_terms(replace(draft, layers=0), view)
        groups.append((ParameterSite(stage, kind), shared))
        for plan in plans:
            native = native_layer_id(plan)
            local = draft_terms(replace(draft, layers=1, layer_plans=LayerSequence.from_layers((plan,))), view)
            for term in shared:
                local.remove(term)
            groups.append((ParameterSite(stage, f"{kind}.layers.{native}", Slot.of(plan.index), Slot.of(native)), local))
    return _Component(component, plans, (stage,) * len(plans), tuple(groups),
                      draft.hidden_size, _dtype(draft.activation_dtype), Slot.of(draft))


def _vision_component(model: ModelSpec, ctx: ObligationDerivationContext, *, include_weights: bool) -> _Component:
    if not model.vision.present:
        raise ModelingError("source_vision_component_missing")
    vision = model.vision.value
    groups: dict[Slot[int], list[WeightTerm]] = {}
    weights = vision_weight_terms(
        model, include_vision=Slot.of(True), parallel=Slot.of(ctx.parallel), runtime=ctx.runtime,
    ) if include_weights else ()
    for term in weights:
        layer = term.parameter_instance.removeprefix("l")
        groups.setdefault(Slot.of(int(layer)) if layer.isdecimal() else EMPTY_SLOT, []).append(term)
    return _Component(
        "vision_encoder", (), (0,) * vision.layers,
        tuple((ParameterSite(0, f"vision.blocks.{layer.value}" if layer.present else "vision", layer, layer), terms)
              for layer, terms in groups.items()),
        vision.hidden_size, _dtype(model.quant.value.native_format),
    )


def _component(
    model: ModelSpec, ctx: ObligationDerivationContext, kind: StepComponent, *, include_weights: bool,
) -> _Component:
    if kind in {"draft_mtp", "draft_eagle3"}:
        return _draft_component(model, ctx, kind, include_weights=include_weights)
    if kind == "vision_encoder":
        return _vision_component(model, ctx, include_weights=include_weights)
    counts = ctx.runtime.value.pp_layer_partition.value_or(()) if ctx.runtime.present else ()
    stages = layer_stage_map(model, ctx.parallel, counts)
    partition = tuple(stages.count(stage) for stage in range(ctx.parallel.pp))
    if kind == "dit_backbone" and not model.lowering_hints.dit_config.present:
        raise ModelingError("source_dit_component_missing")
    weights = tuple(_layer_groups(model, ctx, kind, partition)) if include_weights else ()
    return _Component(kind, tuple(model.layer_plans), stages, weights,
                      model.hidden_size, _dtype(model.quant.value.native_format))


@dataclass(frozen=True, slots=True)
class _Selection:
    layers: frozenset[int]
    stages: tuple[int, ...]
    embeddings: bool
    final: bool


def _select(
    component: _Component, ctx: ObligationDerivationContext, boundary: FullComponentStepBoundary | LayerSliceBoundary,
    request: StepRequest,
) -> _Selection:
    if isinstance(boundary, LayerSliceBoundary):
        start, end = boundary.exec_layer_start, boundary.exec_layer_end
        if not 0 <= start < end <= len(component.stages):
            raise ModelingError(f"source_layer_slice_out_of_range:{start}:{end}:{len(component.stages)}")
        stages = tuple(sorted(set(component.stages[start:end])))
        return _Selection(frozenset(range(start, end)), stages, False, False)
    start, end = boundary.stage_start, boundary.stage_end
    if not 0 <= start < end <= ctx.parallel.pp:
        raise ModelingError(f"source_stage_range_invalid:{start}:{end}:{ctx.parallel.pp}")
    stages = tuple(range(start, end))
    selected = frozenset(i for i, stage in enumerate(component.stages) if stage in stages)
    first, last = min(component.stages, default=0), max(component.stages, default=0)
    if not selected:
        raise ModelingError(f"source_component_stage_range_empty:{component.kind}:{start}:{end}")
    return _Selection(selected, stages, first in stages and (request.scope == "model" or component.kind != "target"),
                      last in stages and (request.scope == "model" or component.kind != "target"))


@dataclass(slots=True)
class _Obligations:
    entries: list[SourceObligationEntry]
    inputs: list[DirectedInputBinding]
    transitions: list[StateTransitionObligation]
    exits: list[PublishedExitObligation]

    def __init__(self) -> None:
        self.entries = []
        self.inputs = []
        self.transitions = []
        self.exits = []

    def ledger(self, checkpoint: str, step: StepBoundary, boundary: StepBoundaryContract) -> SourceObligationLedger:
        base = derive_source_obligation_ledger(checkpoint, step, self.entries)
        inputs, transitions, exits = tuple(self.inputs), tuple(self.transitions), tuple(self.exits)
        formal = Slot.of(boundary)
        digest = canonical_sha256((base.canonical_sha256, formal, inputs, transitions, exits))
        return replace(base, canonical_sha256=digest, input_bindings=inputs,
                       state_transitions=transitions, published_exits=exits, formal_boundary=formal)


def _active_replicas(
    request: StepRequest, ctx: ObligationDerivationContext,
) -> Iterator[tuple[int, tuple[tuple[int, int], ...], int, int]]:
    parallel = ctx.parallel
    if request.requests_by_replica or request.requests:
        batches = request.requests_by_replica or ((0, request.requests),)
        replica_ids = {replica for replica, _ in batches}
        if len(replica_ids) != len(batches) or any(not 0 <= i < parallel.dp for i in replica_ids):
            raise ModelingError("source_request_replicas_invalid")
        for replica, views in sorted(batches):
            active = tuple(v for v in views if not v.padding and v.q_len > 0)
            if active:
                yield (
                    replica, tuple((v.context, v.q_len) for v in active),
                    sum(v.verify_query_len if v.phase == "decode" else v.q_len for v in active),
                    sum(
                        v.verify_query_len if v.phase == "decode" else (1 if ctx.sample_prefill_logits else v.q_len)
                        for v in active if v.samples
                    ),
                )
        return
    counts = (request.sequences,) * parallel.dp if isinstance(request.sequences, int) else request.sequences
    if len(counts) > parallel.dp or any(count < 0 for count in counts):
        raise ModelingError("source_request_replica_counts_invalid")
    for replica, count in enumerate(counts):
        if count:
            rows = request.tokens * count
            yield replica, ((request.context, request.tokens),) * count, rows, rows if request.phase == "decode" else count


def _parameter_operands(
    model: ModelSpec, component: _Component, selection: _Selection,
    ctx: ObligationDerivationContext, replica: int,
    manifest: Slot[CheckpointManifest], bindings: dict[int, LayerQuantBinding], logit_rows: int,
) -> Iterator[ParameterObligation]:
    include_logits = component.kind != "target" or logit_rows > 0
    if not include_logits and selection.final:
        # An unsampled prefill publishes the residual before the whole model
        # head, including final normalization and any multi-stream collapse.
        selection = replace(selection, final=False)
    routes = {r.exec_layer_idx: r for r in ctx.expert_routes if r.replica == replica}
    weights_by_layer = {site.exec_idx.value: terms for site, terms in component.weights if site.exec_idx.present}
    explicit_placement = (
        ctx.runtime.present
        and "expert_slot_policy" in ctx.runtime.value.routing
        and ctx.runtime.value.routing["expert_slot_policy"] == POLICY_EXPLICIT
    )
    placements: dict[int, tuple[ExpertPlacement, ...]] = {}
    for plan in component.plans:
        route = routes.pop(plan.index, None)
        if route is not None and plan.num_experts <= 0:
            raise ModelingError(f"source_expert_route_without_experts:{plan.index}")
        # A uniform EP partition covers the full checkpoint expert axis.
        # Preserve individual slots where their identity affects the binding.
        if plan.index in selection.layers and plan.num_experts > 0 and (
            route is not None or explicit_placement or ctx.parallel.redundant_experts_per_rank
            or (manifest.present and ctx.parallel.ep > 1)
            or any(term.quant.value_or(model.quant.value).expert_quant_overrides
                   for term in weights_by_layer.get(plan.index, ()))
        ):
            placements[plan.index] = expert_placements(
                plan, ctx.parallel, ctx.runtime, Slot.of(route) if route is not None else EMPTY_SLOT,
            )
    if routes:
        raise ModelingError(f"source_expert_route_unknown_layers:{tuple(routes)}")
    sites = {site.native_id.value: site for site, _ in component.weights
             if site.native_id.present and site.exec_idx.value in selection.layers}
    if manifest.present:
        obligations = manifest_parameter_obligations(
            manifest.value, component.kind, replica, sites, selection.stages,
            embeddings=selection.embeddings, final=selection.final, placements=placements,
        )
        yield from (row for row in obligations if include_logits or row[1].consumer_role != "lm_head")
        return
    for site, terms in component.weights:
        if site.stage not in selection.stages or (site.exec_idx.present and site.exec_idx.value not in selection.layers):
            continue
        if site.exec_idx.present:
            routes_here = placements.get(site.exec_idx.value)
            quant_here = bindings.get(site.exec_idx.value)
        else:
            routes_here, quant_here = None, None
            terms = tuple(t for t in terms if _has_global_weight(t, selection))
        if component.kind == "target":
            terms = tuple(term for term in terms if target_parameter_is_active(term, model, site.exec_idx))
        obligations = catalog_parameter_obligations(
            terms, site, component.kind, replica, model.quant.value,
            Slot.of(quant_here) if quant_here is not None else EMPTY_SLOT,
            Slot.of(routes_here) if routes_here is not None else EMPTY_SLOT,
        )
        yield from (row for row in obligations if include_logits or row[1].consumer_role != "lm_head")


def _has_global_weight(term: WeightTerm, selection: _Selection) -> bool:
    if term.category in {"embedding", "vision_pos"} or term.name in {"vision_patch", "vision_patch_bias"}:
        return selection.embeddings
    return selection.final


def _add_state(
    out: _Obligations, model: ModelSpec, component: _Component, selection: _Selection,
    ctx: ObligationDerivationContext, geometry: StateGeometry, replica: int,
) -> None:
    if component.kind in {"vision_encoder", "dit_backbone"}:
        return
    model, geometry = draft_state_geometry(model, component.draft, geometry)
    measures = state_measures(model, component.plans, selection.layers, geometry, folded_mqsmla=ctx.folded_mqsmla)
    for layer in sorted(selection.layers):
        for plane, measure in measures[layer].items():
            entry, transition = state_transition(
                component.kind, replica, component.plans[layer], plane, geometry.version, measure,
            )
            out.entries.append(entry)
            out.transitions.append(transition)
    out.inputs.extend(state_operands(
        component.kind, component.plans, component.stages, selection.layers, geometry, replica, measures,
    ))


def _cut(cut: CutTensorContract, expected_shape: tuple[int, ...]) -> CutTensorContract:
    if not cut.layout.strip() or (cut.shape and cut.shape != expected_shape):
        raise ModelingError(f"source_cut_tensor_contract_mismatch:{cut.cut_port.value}:{cut.shape}:{expected_shape}")
    return replace(cut, shape=expected_shape) if not cut.shape else cut


def _residual_width(component: _Component, layer: int) -> int:
    """Width after a layer, before the model head collapses any residual streams."""
    plan = component.plans[layer]
    return component.width * (plan.hc_mult if plan.hyper_connections and plan.hc_mult > 1 else 1)


def _interface_geometry(
    model: ModelSpec, component: _Component, selection: _Selection,
    boundary: FullComponentStepBoundary | LayerSliceBoundary, ctx: ObligationDerivationContext,
    request: StepRequest, sequence_count: int, rows: int, logit_rows: int,
) -> tuple[PortName, DTypeCode, tuple[int, ...], SourceKind, PortName, DTypeCode, tuple[int, ...]]:
    shape: tuple[int, ...] = (rows, component.width)
    dtype = component.dtype
    first = min(selection.layers)
    entry_port, exit_port = PortName("hidden_states"), PortName("hidden_states")
    entry_dtype = dtype
    exit_shape = shape
    source_kind: SourceKind = "step_input"
    if isinstance(boundary, LayerSliceBoundary):
        entry = _cut(boundary.entry_cut, shape)
        exit_cut = _cut(boundary.exit_cut, shape)
        entry_port, entry_dtype = entry.cut_port, entry.dtype
        exit_port, dtype, exit_shape = exit_cut.cut_port, exit_cut.dtype, exit_cut.shape
        source_kind = "ephemeral_cut"
    elif component.kind == "vision_encoder":
        vision = model.vision.value
        runtime = ctx.runtime.value if ctx.runtime.present else Software()
        # The catalog geometry is per sequence. Without a media declaration,
        # the caller's total rows already describe the patch input.
        patches, _, _, _ = media_geometry(runtime, vision, request.media_tokens_per_sequence.value_or(0))
        total_patches = sequence_count * patches if patches else rows
        shape = (total_patches, vision.patch_input_width)
        entry_port = PortName("patches")
        exit_port = PortName("media_features")
        merged_rows = (
            sequence_count * request.media_tokens_per_sequence.value_or(vision.merged_tokens(patches))
            if patches else vision.merged_tokens(total_patches)
        )
        exit_shape = (merged_rows, vision.out_hidden_size or model.hidden_size)
    elif component.kind == "dit_backbone":
        dit = model.lowering_hints.dit_config
        width = dit.value.latent_width() if dit.present else 0
        if not dit.present or width <= 0:
            raise ModelingError("source_dit_config_invalid")
        shape = (rows, width) if first == 0 else shape
        entry_port = PortName("latents") if first == 0 else entry_port
        if selection.final:
            # CFG combines the branch predictions into one per original latent.
            scale = ctx.denoise_cfg_scale
            if sequence_count % scale or rows % scale:
                raise ModelingError(f"source_denoise_cfg_incomplete_group:{sequence_count}:{rows}:{scale}")
            exit_port, exit_shape = PortName("noise_prediction"), (rows // scale, width)
    elif component.draft.present:
        draft = component.draft.value
        shape = (rows, draft.input_width)
        entry_port = PortName("target_features")
        if selection.final and (draft.output_head_owned or draft.target_shared_lm_head):
            exit_port, exit_shape = PortName("logits"), (rows, draft.vocab_size)
    elif component.kind == "target":
        if selection.embeddings and not model.is_standalone_draft:
            entry_port, entry_dtype, shape = PortName("input_ids"), DTypeCode.INT64, (rows,)
        elif first > 0:
            shape = (rows, _residual_width(component, first - 1))
        if selection.final and logit_rows and not model.is_standalone_draft:
            exit_port, exit_shape = PortName("logits"), (logit_rows, model.vocab_size)
        else:
            exit_shape = (rows, _residual_width(component, max(selection.layers)))
    return entry_port, entry_dtype, shape, source_kind, exit_port, dtype, exit_shape


def _entry_operand(
    component: _Component, selection: _Selection, replica: int, entry_port: PortName,
    entry_dtype: DTypeCode, shape: tuple[int, ...], source_kind: SourceKind,
) -> DirectedInputBinding:
    first = min(selection.layers)
    native = native_layer_id(component.plans[first]) if component.plans else first
    stage = component.stages[first]
    prefix = f"{component.kind}.replica{replica}"
    return DirectedInputBinding(
        replica, stage, Slot.of(first), Slot.of(native), "entry", entry_port, source_kind,
        NodeId(f"{prefix}.stage{stage}.{entry_port.value}"), "payload", 0,
        contiguous_map(shape, bits_per_elem(entry_dtype.value)),
    )


def _add_interfaces(
    out: _Obligations, model: ModelSpec, component: _Component, selection: _Selection,
    boundary: FullComponentStepBoundary | LayerSliceBoundary, ctx: ObligationDerivationContext,
    request: StepRequest, replica: int, sequence_count: int, rows: int, logit_rows: int,
) -> None:
    entry_port, entry_dtype, shape, source_kind, exit_port, dtype, exit_shape = _interface_geometry(
        model, component, selection, boundary, ctx, request, sequence_count, rows, logit_rows,
    )
    out.inputs.append(_entry_operand(component, selection, replica, entry_port, entry_dtype, shape, source_kind))
    stage = component.stages[max(selection.layers)]
    out.exits.append(PublishedExitObligation(
        NodeId(f"{component.kind}.replica{replica}.stage{stage}.exit"), exit_port, dtype, exit_shape,
    ))


def _formal_boundary(model: ModelSpec, boundary: Boundary, parallel: ParallelSpec) -> StepBoundaryContract:
    if isinstance(boundary, StepBoundary):
        component: StepComponent = "dit_backbone" if model.lowering_hints.dit_config.present else "target"
        return FullComponentStepBoundary(component=component, stage_end=parallel.pp)
    return boundary


def _draft_state_calls(
    model: ModelSpec, ctx: ObligationDerivationContext, schedule: tuple[DraftCall, ...], block: int, version_start: int,
) -> Iterator[tuple[DraftCall, _Component, _Selection, StateGeometry]]:
    components: dict[str, _Component] = {}
    versions: dict[int, int] = {}
    for call in schedule:
        draft = call.draft
        if draft.kind not in {"mtp", "eagle3"}:
            continue
        component = components.get(draft.kind)
        if component is None:
            kind: StepComponent = "draft_eagle3" if draft.kind == "eagle3" else "draft_mtp"
            component = components[draft.kind] = _draft_component(
                model, replace(ctx, draft=Slot.of(draft)), kind, include_weights=False,
            )
        version = versions.get(call.replica, version_start)
        versions[call.replica] = version + 1
        yield call, component, _Selection(call.layers, (ctx.parallel.pp - 1,), False, False), StateGeometry(
            ctx.parallel, ctx.runtime, block, call.phase, call.sequences, version,
        )


def bind_logical_boundary(
    graph: LogicalModelGraph, model: ModelSpec, ctx: ObligationDerivationContext, request: StepRequest, boundary: Boundary,
    *, packed_projection_ports: Mapping[tuple[int, str], tuple[PortName, ...]] = MappingProxyType({}),
    hidden_outputs: Mapping[int, PortRef] = MappingProxyType({}),
) -> LogicalModelGraph:
    """Attach source bindings, state effects and exits to actual graph operations."""
    formal = _formal_boundary(model, boundary, ctx.parallel)
    if isinstance(formal, SyntheticMicroGraphBoundary):
        raise ModelingError("materialized_logical_boundary_requires_component")
    model = normalize_model(model)
    component = _component(model, ctx, formal.component, include_weights=True)
    selection = _select(component, ctx, formal, request)
    cache_model = _cache_model(model, Slot.of(graph.checkpoint_quant))
    block = ctx.cache_block_tokens.value_or(graph.checkpoint_quant.cache_state_abi.kv_block_size_tokens)
    quant = {b.layer_idx: b for b in graph.checkpoint_quant.layer_bindings}
    active = {replica: (sequences, rows, logit_rows)
              for replica, sequences, rows, logit_rows in _active_replicas(request, ctx)}
    interfaces = {
        replica: _interface_geometry(model, component, selection, formal, ctx, request, len(sequences), rows, logit_rows)
        for replica, (sequences, rows, logit_rows) in active.items()
    }
    hidden_ranks = {
        replica for replica, (_, _, _, _, port, _, _) in interfaces.items()
        if component.kind == "target" and (request.scope == "body" or port.value == "hidden_states")
    }
    if hidden_outputs.keys() != hidden_ranks:
        raise ModelingError(f"source_hidden_exit_replicas_mismatch:{sorted(hidden_outputs)}:{sorted(hidden_ranks)}")
    if Counter(rank for rank, _ in graph.nodes_by_rank if rank in hidden_ranks) != Counter(hidden_ranks):
        raise ModelingError("source_hidden_exit_rank_not_unique")
    draft_calls: dict[int, list[tuple[DraftCall, _Component, _Selection, StateGeometry]]] = {}
    schedule = tuple(draft_schedule(model, ctx.runtime, ctx.draft, request, ctx.iterations))
    for draft_call in _draft_state_calls(model, ctx, schedule, block, request.state_version):
        draft_calls.setdefault(draft_call[0].replica, []).append(draft_call)
    bound = []
    effects: list[LogicalStateEffect] = []
    publications: list[LogicalPublishedOutput] = []
    for replica, rank_nodes in graph.nodes_by_rank:
        if replica not in active:
            bound.append((replica, rank_nodes))
            continue
        nodes = list(rank_nodes)
        bindings: dict[int, list[DirectedInputBinding]] = {}
        consumers: dict[tuple[int, str], int] = {}
        state_owners: dict[tuple[bool, str], dict[tuple[int, StateObligationPlane], int]] = {}
        state_readers: dict[tuple[bool, str], dict[tuple[int, str], int]] = {}
        found_calls = draft_calls.get(replica)
        draft_calls_for_rep = () if found_calls is None else found_calls
        draft_call_ids = tuple(call.call_id for call, _, _, _ in draft_calls_for_rep)
        consumers_mut: dict[str, list[LogicalOpNode]] = {}
        for n in nodes:
            for d in n.data_deps:
                consumers_mut.setdefault(d, []).append(n)
        consumers_by_id = {k: tuple(v) for k, v in consumers_mut.items()}
        draft_step_idx = 0
        draft_seen_non_neg = False
        draft_seen_layers: set[tuple[int, StateObligationPlane]] = set()
        entry = None
        for i, node in enumerate(nodes):
            draft = node.role == "draft"
            if draft == component.draft.present:
                layer = parameter_consumer_layer(node)
                ports = packed_projection_ports.get((replica, node.op_id))
                for role in (*parameter_consumer_roles(node, ports if ports is not None else ()), *_fused_projection_roles(node, consumers_by_id)):
                    consumers.setdefault((layer, role), i)
                if entry is None and (
                    "analysis_input" in (*node.data_deps, *node.control_deps)
                    or not (node.data_deps or node.control_deps)
                ):
                    entry = i
            planes = logical_state_planes(node)
            if draft and draft_call_ids:
                if node.layer_idx == -1:
                    if draft_seen_non_neg and node.speculative_role != Slot.of("draft_step") and draft_step_idx + 1 < len(draft_call_ids):
                        draft_step_idx += 1
                        draft_seen_non_neg = False
                        draft_seen_layers.clear()
                else:
                    if any((node.layer_idx, pl) in draft_seen_layers for pl in planes) and draft_step_idx + 1 < len(draft_call_ids):
                        draft_step_idx += 1
                        draft_seen_layers.clear()
                    draft_seen_non_neg = True
                    for pl in planes:
                        draft_seen_layers.add((node.layer_idx, pl))
                call_id = draft_call_ids[draft_step_idx]
            else:
                call_id = ""
            owners = state_owners.setdefault((draft, call_id), {})
            readers = state_readers.setdefault((draft, call_id), {})
            for plane in planes:
                owners[node.layer_idx, plane] = i
                readers.setdefault((node.layer_idx, plane), i)
            for read_plane in state_reader_planes(node):
                readers[node.layer_idx, read_plane] = i
        sequences, _, logit_rows = active[replica]
        for _, binding in _parameter_operands(model, component, selection, ctx, replica, EMPTY_SLOT, quant, logit_rows):
            if (consumer := consumers.get((binding.consumer_layer_exec_idx.value_or(-1), binding.consumer_role))) is not None:
                bindings.setdefault(consumer, []).append(binding)
        geometry = StateGeometry(ctx.parallel, ctx.runtime, block, request.phase, sequences, request.state_version)
        effects.extend(bind_state_effects(
            nodes, replica, cache_model, component.kind, component.plans, component.stages,
            selection.layers, component.draft, geometry, ctx.folded_mqsmla,
            state_owners.get((component.draft.present, ""), {}),
            state_readers.get((component.draft.present, ""), {}), bindings,
        ))
        for call, draft_component, selection_draft, draft_geometry in draft_calls.get(replica, ()):
            effects.extend(bind_state_effects(
                nodes, replica, model, draft_component.kind, draft_component.plans, draft_component.stages,
                selection_draft.layers, draft_component.draft, draft_geometry, ctx.folded_mqsmla,
                state_owners.get((True, call.call_id), {}), state_readers.get((True, call.call_id), {}), bindings,
            ))
        entry_port, entry_dtype, shape, source_kind, exit_port, exit_dtype, exit_shape = interfaces[replica]
        if entry is not None:
            binding = _entry_operand(component, selection, replica, entry_port, entry_dtype, shape, source_kind)
            bindings.setdefault(entry, []).append(binding)
        for i, inputs in bindings.items():
            node = nodes[i]
            sources = tuple(LogicalSourceBinding(binding, node.op_id) for binding in inputs)
            nodes[i] = replace(node, source_bindings=(*node.source_bindings, *sources))
        stage = component.stages[max(selection.layers)]
        exit_id = f"{formal.component}.replica{replica}.stage{stage}.exit"
        if replica in hidden_ranks:
            index, output = resolve_hidden_exit_publication(
                nodes, hidden_outputs[replica], stage=stage, dtype=exit_dtype, exit_shape=exit_shape, exit_id=exit_id,
            )
        else:
            index, output = select_component_exit_publication(
                nodes, exit_port, exit_shape, draft=component.draft.present, exit_id=exit_id,
            )
        publications.append(((replica, nodes[index].op_id), output.name, exit_id, exit_port.value, exit_shape))
        for node in nodes:
            if (port := node.published_call_output_port.value_or("")) and node.logical_outputs:
                key = replica, node.op_id
                output = node.logical_outputs[0]
                shape = (prod(output.shape),) if port == "draft_ready" else output.shape
                publications.append((key, output.name, call_exit_id(key, port), port, shape))
        used = {dep for node in nodes for dep in (*node.data_deps, *node.control_deps)}
        bound.append((replica, tuple(
            replace(node, is_component_exit=True)
            if node.op_id not in used and node.semantic_kind == "token_commit"
            and not node.is_component_exit else node for node in nodes
        )))
    return replace(graph, nodes_by_rank=tuple(bound), state_effects=tuple(effects), published_outputs=tuple(publications))


def _synthetic(out: _Obligations, boundary: SyntheticMicroGraphBoundary) -> None:
    seen = {decl.source_id for decl in boundary.declared_sources}
    if len(seen) != len(boundary.declared_sources) or not seen or not boundary.declared_exits:
        raise ModelingError("source_synthetic_boundary_requires_unique_sources_and_exits")
    for decl in boundary.declared_sources:
        source = decl.source_id.value
        out.inputs.append(DirectedInputBinding(
            0, 0, EMPTY_SLOT, EMPTY_SLOT, "entry", PortName(source),
            decl.source_kind, decl.source_id, decl.plane_kind, 0, contiguous_map(decl.shape, bits_per_elem(decl.dtype.value)),
        ))
        if decl.source_kind == "weight_plane":
            kind: ObligationKind = (
                "bias" if decl.plane_kind == "bias" else "scale" if decl.plane_kind in {"scale", "zero_point"} else "weight"
            )
            out.entries.append(SourceObligationEntry(
                "synthetic_micro_graph", EMPTY_SLOT, EMPTY_SLOT, source, decl.plane_kind, kind, decl.dtype.value,
            ))
    for exit in boundary.declared_exits:
        contiguous_map(exit.logical_shape, bits_per_elem(exit.dtype.value))
    out.exits.extend(boundary.declared_exits)


def _finish(
    out: _Obligations, checkpoint: str, geometry: StepBoundary, formal: StepBoundaryContract,
    env: Environment, boundary: Boundary, scope: ObligationScope,
) -> SourceObligationLedger:
    if not out.inputs or not out.exits:
        raise ModelingError("source_boundary_has_no_active_bindings")
    exits = tuple(exit.exit_port.value for exit in out.exits)
    for legacy in (env, boundary):
        if isinstance(legacy, StepBoundary) and legacy.commit_outputs and legacy.commit_outputs != exits:
            raise ModelingError("source_step_boundary_commit_outputs_mismatch")
    out.entries.extend(SourceObligationEntry(
        scope, EMPTY_SLOT, EMPTY_SLOT, exit.exit_node_id.value, exit.exit_port.value, "commit_output", exit.dtype.value,
    ) for exit in out.exits)
    return out.ledger(checkpoint, replace(geometry, commit_outputs=exits), formal)


def verify_catalog_reduction(
    model: ModelSpec, retained_indices: tuple[int, ...], *,
    full_stage_layers: tuple[int, ...], retained_stage_layers: tuple[int, ...],
    inventory: CatalogReductionInventory,
    full_routing: tuple[CatalogRoutedOccurrence, ...],
    retained_routing: tuple[CatalogRoutedOccurrence, ...],
) -> CatalogReductionReceipt:
    """INV-REDUCED-HOMOMORPHISM: bind retained evidence and full-scale source multiplicities."""

    full, retained = _bind_reduced_word(model, retained_indices, full_stage_layers, retained_stage_layers, inventory)
    verify_reduced_routing(model.layer_plans, retained_indices, full, full_routing, retained_routing)
    return CatalogReductionReceipt(
        retained_indices, full, retained, tuple(sorted(Counter(full).items())),
        canonical_sha256((model, full, retained, retained_indices, inventory, full_routing, retained_routing)),
    )

def derive_source_ledger(
    model_spec: ModelSpec, quant_header: QuantHeader, env: Environment, request: StepRequest, boundary: Boundary,
) -> SourceObligationLedger:
    """Bind source parameters, state versions and published exits for one step.

    The digest commits the Wave 5R0 entry digest, formal boundary, ordered
    directed bindings, state transitions and published exits in that order.
    """
    ctx, env_quant = _context(env)
    model, checkpoint, manifest, resolved = _quant_inputs(model_spec, quant_header, env_quant)
    count = request.sequences if isinstance(request.sequences, int) else sum(request.sequences)
    scope = request.scope
    geometry = StepBoundary(request.phase, request.tokens, request.context, count, scope)
    geometry_fields = (geometry.phase, geometry.tokens, geometry.context, geometry.sequences, geometry.scope)
    for legacy in (env, boundary):
        if isinstance(legacy, StepBoundary) and (
            legacy.phase, legacy.tokens, legacy.context, legacy.sequences, legacy.scope
        ) != geometry_fields:
            raise ModelingError("source_step_boundary_geometry_mismatch")
    if request.state_version < 0:
        raise ModelingError("source_state_version_invalid")
    formal = _formal_boundary(model, boundary, ctx.parallel)
    out = _Obligations()
    if isinstance(formal, SyntheticMicroGraphBoundary):
        _synthetic(out, formal)
        return _finish(out, checkpoint, geometry, formal, env, boundary, formal.boundary_kind)
    model = normalize_model(model)
    component = _component(model, ctx, formal.component, include_weights=True)
    if component.draft.present and not manifest.present:
        draft_repo = component.draft.value.checkpoint_repo or next(
            (val for key, val in reversed(component.draft.value.source) if key == "checkpoint_repo"),
            "",
        )
        if draft_repo:
            checkpoint = draft_repo
    selection = _select(component, ctx, formal, request)
    runtime_block = ctx.runtime.value.kv_block_size if ctx.runtime.present else Software().kv_block_size
    block = ctx.cache_block_tokens.value_or(
        resolved.value.cache_state_abi.kv_block_size_tokens if resolved.present else runtime_block,
    )
    quant_by_layer = {b.layer_idx: b for b in resolved.value.layer_bindings} if resolved.present else {}
    cache_model = _cache_model(model, resolved)
    for replica, sequences, rows, logit_rows in _active_replicas(request, ctx):
        if not sequences or rows <= 0 or any(min(history, query) < 0 for history, query in sequences):
            raise ModelingError("source_request_has_invalid_active_geometry")
        start = len(out.inputs)
        for entry, binding in _parameter_operands(model, component, selection, ctx, replica, manifest, quant_by_layer, logit_rows):
            out.entries.append(entry)
            out.inputs.append(binding)
        if manifest.present and len(out.inputs) == start:
            raise ModelingError(f"source_checkpoint_has_no_parameters_in_boundary:{manifest.value.checkpoint_id}")
        _add_state(out, cache_model, component, selection, ctx,
                   StateGeometry(ctx.parallel, ctx.runtime, block, request.phase, sequences, request.state_version), replica)
        _add_interfaces(out, model, component, selection, formal, ctx, request, replica, len(sequences), rows, logit_rows)
    schedule = tuple(draft_schedule(model, ctx.runtime, ctx.draft, request, ctx.iterations))
    for call, draft, selection_draft, draft_geometry in _draft_state_calls(model, ctx, schedule, block, request.state_version):
        _add_state(out, model, draft, selection_draft, ctx, draft_geometry, call.replica)
    out.exits.extend(scheduled_call_outputs(
        model, component.plans, component.stages, selection.layers, ctx.parallel, ctx.gdn_prefill_chunk_size,
        request, schedule,
    ))
    return _finish(out, checkpoint, geometry, formal, env, boundary, component.kind)


__all__ = ("CheckpointManifest", "ExpertRoute", "ObligationDerivationContext", "bind_logical_boundary", "derive_source_ledger")
