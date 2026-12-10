# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Plane ownership and state geometry from the catalog cache contracts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from math import ceil
from types import MappingProxyType
from typing import Literal

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.conservation import (
    DirectedInputBinding,
    NodeId,
    ObligationKind,
    PortName,
    PublishedExitObligation,
    SourceObligationEntry,
    SourcePlaneKind,
    StateObligationPlane,
    StateTransitionObligation,
    StepComponent,
    is_dsa_index_carry,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalStateEffect, call_exit_id
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import AuxiliarySpec, DraftSpec
from mindie_agent.sim.schema.parallel import ParallelSpec, local_kv_heads
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.structure_native import (
    MQSMLA_COMPRESSED_ROW_BYTES,
    MQSMLA_WINDOW_ROW_BYTES,
)
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .cache_components import layer_cache_components
from .cache_draft import _draft_cache_model, _draft_cache_parallel, _effective_draft_sequence_tokens
from .cache_format import gqa_kv_formats
from .cache_ownership import cache_component_ranges
from .checkpoint_reader import bits_per_elem
from .config import config_mapping, entry_value, replace_declarations
from .context_parallel import cp_interleave
from .draft_geometry import draft_layer_plans
from .draft_spec import effective_draft_context_cap, optional_draft_spec
from .parameter_obligations import contiguous_map, native_layer_id


@dataclass(frozen=True, slots=True)
class StateGeometry:
    parallel: ParallelSpec
    runtime: Slot[Software]
    block: int
    phase: str
    # Per-sequence history and query lengths (padding excluded).
    sequences: tuple[tuple[int, int], ...]
    version: int


@dataclass(frozen=True, slots=True)
class StatePlaneMeasure:
    resident: int = 0
    prior: int = 0
    write: int = 0

    def __add__(self, other: StatePlaneMeasure) -> StatePlaneMeasure:
        return StatePlaneMeasure(self.resident + other.resident, self.prior + other.prior, self.write + other.write)


_LOCAL_COMPONENT_PLANES: tuple[tuple[str, StateObligationPlane], ...] = (
    ("window", "local_window_kv"),
    ("mla_kv", "kv_latent"),
    ("compressed_kv", "kv_latent"),
    ("index_k", "dsa_index"),
    ("recurrent_state", "ssm"),
    ("conv_state", "conv"),
    ("compressor_state", "conv"),
    ("index_compressor_state", "conv"),
    ("index_pool_tail", "conv"),
    ("ple_conv_state", "conv"),
)
_FIXED_STATE_COMPONENTS = frozenset({"recurrent_state", "conv_state", "ple_conv_state"})
_UPDATED_RING_COMPONENTS = frozenset({"compressor_state", "index_compressor_state", "index_pool_tail"})


def folded_mqsmla_model(model: ModelSpec) -> ModelSpec:
    """Apply the explicitly selected 544/320 byte ABI to eligible window/long planes."""
    declared = entry_value(model.metadata, "cache_representations")
    regions = dict(config_mapping(declared.value)) if declared.present else {}
    # The ABI packs a full 512-element row. Scales are BF16 per 32 FP8 or 16 FP4 elements.
    packed: JsonObject = {
        "window": {"dtype": "fp8_e4m3", "group_size": 32, "scale_dtype": "bf16"},
        "compressed_kv": {"dtype": "fp4_e2m1", "group_size": 16, "scale_dtype": "bf16"},
    }
    regions.update(packed)
    return replace(model, metadata=replace_declarations(model.metadata, {"cache_representations": regions}))


def _sizes(
    model: ModelSpec, plan: LayerPlan, geometry: StateGeometry, history: int, query: int, *, padded: bool,
) -> dict[str, float]:
    runtime = geometry.runtime
    interleave = cp_interleave(runtime) if runtime.present else geometry.block
    return layer_cache_components(
        model, plan, geometry.parallel, history + query, capacity_padded=padded,
        interleave=interleave, block_size=Slot.of(geometry.block), runtime=runtime,
        query_tokens=Slot.of(query) if query else EMPTY_SLOT, phase=geometry.phase,
    )


def _measures(model: ModelSpec, plan: LayerPlan, geometry: StateGeometry) -> dict[str, StatePlaneMeasure]:
    totals: dict[str, StatePlaneMeasure] = {}
    interleave = cp_interleave(geometry.runtime) if geometry.runtime.present else geometry.block
    for (history, query), count in Counter(geometry.sequences).items():
        ranges = cache_component_ranges(
            model, plan, geometry.parallel, sequence_tokens=history + query, prefix_tokens=0,
            interleave=interleave, rank=EMPTY_SLOT, capacity_padded=True, runtime=geometry.runtime,
            query_tokens=Slot.of(query), block_size=Slot.of(geometry.block), phase=geometry.phase,
        )
        prior = _sizes(model, plan, geometry, history, 0, padded=False) if history else {}
        # The saturated window stays the same size when new rows overwrite older rows.
        overwritten = (
            _sizes(model, plan, geometry, 0, query, padded=False)
            if (history and (plan.window or plan.compressor_state_rows or plan.index_kpool > 1)) else {}
        )
        for row in ranges:
            component = row.component
            existing = prior.get(component, 0.0)
            if component in _FIXED_STATE_COMPONENTS:
                write = row.valid_bytes
            elif component in _UPDATED_RING_COMPONENTS or (
                plan.window and component in {"window", "gqa_kv", "mla_kv"}
            ):
                write = overwritten.get(component, row.valid_bytes)
            else:
                write = max(0.0, row.valid_bytes - existing)
            current = StatePlaneMeasure(count * ceil(row.allocated_bytes), count * ceil(existing), count * ceil(write))
            totals[component] = totals.get(component, StatePlaneMeasure()) + current
    return totals


def _gqa_planes(
    model: ModelSpec, plan: LayerPlan, geometry: StateGeometry, measure: StatePlaneMeasure,
) -> tuple[StatePlaneMeasure, StatePlaneMeasure]:
    key, value, _ = gqa_kv_formats(model, plan=Slot.of(plan), phase=geometry.phase)
    heads = local_kv_heads(plan.num_kv_heads, geometry.parallel.tp)
    key_bytes = key.row_bytes(heads * plan.head_dim)
    value_bytes = value.row_bytes(heads * (plan.v_head_dim or plan.head_dim))
    row_bytes = key_bytes + value_bytes
    key_shape = StatePlaneMeasure(*(count * key_bytes // row_bytes
                               for count in (measure.resident, measure.prior, measure.write)))
    return key_shape, StatePlaneMeasure(measure.resident - key_shape.resident, measure.prior - key_shape.prior,
                                    measure.write - key_shape.write)


def owned_plane_measures(
    model: ModelSpec, plan: LayerPlan, geometry: StateGeometry, *, folded_mqsmla: bool,
) -> dict[StateObligationPlane, StatePlaneMeasure]:
    use_packed = folded_mqsmla and plan.attention == "mla" and plan.cache_kind == "window_compressed"
    selected = folded_mqsmla_model(model) if use_packed else model
    totals = _measures(selected, plan, geometry)
    if use_packed and plan.window:
        # The catalog measures the allocated page and valid payload separately.
        # These row sizes are part of the selected stack ABI.
        from .cache_components import packed_region_row_bytes

        for region, expected in (("window", MQSMLA_WINDOW_ROW_BYTES), ("compressed_kv", MQSMLA_COMPRESSED_ROW_BYTES)):
            row_bytes = packed_region_row_bytes(selected, region, plan.cache_row_elements, plan=Slot.of(plan),
                                                phase=geometry.phase)
            if row_bytes != expected:
                raise ModelingError(f"source_folded_mqsmla_row_mismatch:{plan.index}:{region}:{row_bytes}!={expected}")
    planes: dict[StateObligationPlane, StatePlaneMeasure] = {}
    for component, plane in _LOCAL_COMPONENT_PLANES:
        measure = totals.get(component)
        if measure is not None and measure.resident > 0:
            planes[plane] = planes.get(plane, StatePlaneMeasure()) + measure
    if (gqa := totals.get("gqa_kv")) is not None and gqa.resident > 0:
        planes["kv_k"], planes["kv_v"] = _gqa_planes(selected, plan, geometry, gqa)
    return planes


def shared_plane_owners(plan: LayerPlan) -> Iterator[tuple[int, StateObligationPlane]]:
    if 0 <= plan.kv_owner_layer_id < plan.index:
        if plan.attention == "mla":
            yield plan.kv_owner_layer_id, "kv_latent"
        elif plan.attention in {"gqa", "projection_only"}:
            yield plan.kv_owner_layer_id, "kv_k"
            yield plan.kv_owner_layer_id, "kv_v"
    if 0 <= plan.index_k_owner_layer_id < plan.index and not plan.owns_index_k:
        yield plan.index_k_owner_layer_id, "dsa_index"


def state_read(
    component: StepComponent, replica: int, stage: int, consumer: LayerPlan,
    owner: LayerPlan, plane: StateObligationPlane, version: int, size: int,
) -> DirectedInputBinding:
    owner_id = native_layer_id(owner)
    # In L0 the local-window read uses the latent source plane kind and has its own source ID.
    source_plane: SourcePlaneKind = "kv_latent" if plane == "local_window_kv" else plane
    return DirectedInputBinding(
        replica, stage, Slot.of(consumer.index), Slot.of(native_layer_id(consumer)),
        "cache", PortName(plane), "state_plane", NodeId(f"{component}.replica{replica}.layer{owner_id}.{plane}"),
        source_plane, version, contiguous_map((size,), bits_per_elem("U8")),
    )


def state_transition(
    component: StepComponent, replica: int, owner: LayerPlan,
    plane: StateObligationPlane, version: int, measure: StatePlaneMeasure,
) -> tuple[SourceObligationEntry, StateTransitionObligation]:
    native = native_layer_id(owner)
    kind: ObligationKind = "recurrent_state_write" if plane in {"ssm", "conv"} else "kv_state_write"
    return (
        SourceObligationEntry(component, Slot.of(native), EMPTY_SLOT, plane, "state", kind, plane, (version, version + 1)),
        StateTransitionObligation(replica, native, plane, measure.resident, measure.write, version, version + 1),
    )

_STATE_READ_PLANES = MappingProxyType({
    "gqa": ("kv_k", "kv_v"),
    "dcp": ("kv_k", "kv_v", "kv_latent"),
    "mla": ("local_window_kv", "kv_latent"),
    "indexer": ("dsa_index",),
    "sparse_indexer": ("dsa_index",),
    "state_gather": ("ssm",),
})


def state_reader_planes(node: LogicalOpNode) -> Iterator[str]:
    yield from _STATE_READ_PLANES.get(node.semantic_kind, ())
    if node.semantic_kind in {"mla", "dcp"} and node.logical_attrs.selection_index_read_bytes.value_or(0.0) > 0:
        yield "dsa_index"


def state_measures(
    model: ModelSpec, plans: tuple[LayerPlan, ...], layers: frozenset[int], geometry: StateGeometry,
    *, folded_mqsmla: bool,
) -> dict[int, dict[StateObligationPlane, StatePlaneMeasure]]:
    owners = {owner for i in layers for owner, _ in shared_plane_owners(plans[i])}
    return {i: owned_plane_measures(model, plans[i], geometry, folded_mqsmla=folded_mqsmla)
            for i in sorted(layers | owners)}


def state_operands(
    component: StepComponent, plans: tuple[LayerPlan, ...], stages: tuple[int, ...], layers: frozenset[int],
    geometry: StateGeometry, replica: int,
    measures: dict[int, dict[StateObligationPlane, StatePlaneMeasure]],
) -> Iterator[DirectedInputBinding]:
    for i in sorted(layers):
        plan, stage = plans[i], stages[i]
        for plane, measure in measures[i].items():
            if measure.prior:
                yield state_read(component, replica, stage, plan, plan, plane, geometry.version, measure.prior)
        for source, plane in shared_plane_owners(plan):
            shared = measures[source].get(plane)
            if shared is not None and shared.prior + shared.write:
                yield state_read(component, replica, stage, plan, plans[source], plane,
                                 geometry.version + 1, shared.prior + shared.write)


def _request_batches(request: StepRequest) -> tuple[tuple[int, tuple[RequestView, ...]], ...]:
    return tuple(sorted(request.requests_by_replica or ((0, request.requests),)))


def _schedule_int(value: JsonValue) -> int:
    return int(value) if isinstance(value, (str, int, float)) and value else 0


def _proposal_width(view: RequestView, configured: int, output_limit: int) -> int:
    generated = 0
    if view.phase == "decode" and view.prompt_tokens:
        generated = max(0, view.context - view.prompt_tokens) + 1 + max(1, view.draft_advanced_tokens)
    if output_limit and (generated >= output_limit or view.phase == "prefill" and view.samples and output_limit == 1):
        return 0
    if view.next_draft_proposal_tokens.present:
        return view.next_draft_proposal_tokens.value
    if view.phase == "prefill" and view.samples:
        return min(configured, max(0, output_limit - 2)) if output_limit else configured
    if view.phase == "decode":
        width = configured or view.draft_proposal_tokens
        return min(width, max(0, output_limit - generated - 1)) if output_limit and generated else width
    return 0


@dataclass(frozen=True, slots=True)
class DraftCall:
    replica: int
    draft: DraftSpec
    call_id: str
    phase: Literal["prefill", "decode"]
    sequences: tuple[tuple[int, int], ...]
    layers: frozenset[int]
    publication: Literal["", "proposals", "draft_ready"] = ""
    bootstrap_logit_rows: Slot[int] = EMPTY_SLOT


def draft_schedule(
    model: ModelSpec, runtime_slot: Slot[Software], draft_slot: Slot[DraftSpec],
    request: StepRequest, iterations: tuple[tuple[int, IterationPlan], ...],
) -> Iterator[DraftCall]:
    """Resolve neural draft calls in schedule order from the declared request views."""
    if not runtime_slot.present or request.scope != "model":
        return
    runtime = runtime_slot.value
    fields = runtime.metadata
    mode = str(entry_value(fields, "draft_mode").value_or(""))
    method = str(entry_value(fields, "spec_method").value_or(mode)).strip().lower()
    if method in {"none", "ngram", "ngram_gpu", "suffix", "suffix_decoding"} or not model.auxiliary.present:
        return
    raw_k = entry_value(fields, "draft_proposal_tokens").value_or(entry_value(fields, "num_speculative_tokens").value_or(0))
    configured = _schedule_int(raw_k)
    if not configured and runtime.dspark.present:
        configured = runtime.dspark.value.step_spec().draft_len
    batches = _request_batches(request)
    scheduled = dict(iterations)
    widths = {
        replica: {
            view.request_id: _proposal_width(view, configured, entry_value(limits, view.request_id).value_or(0))
            for view in views if not view.padding
        }
        for replica, views in batches
        for limits in (scheduled[replica].output_tokens if replica in scheduled else (),)
    }
    if not any(width for widths_here in widths.values() for width in widths_here.values()) and not (
        method and any(v.phase == "prefill" and v.draft_prepare and not v.padding for _, views in batches for v in views)
    ):
        return
    draft = draft_slot.value if draft_slot.present else optional_draft_spec(model, mode or method or "mtp")
    plans = draft_layer_plans(model, mode or method or "mtp")
    n_predict = _schedule_int(entry_value(fields, "multi_module_mtp_n_predict").value_or(0))
    cap = effective_draft_context_cap(draft, runtime.metadata)
    global_steps = max(
        (widths[replica][v.request_id] for replica, views in batches for v in views if v.phase == "decode" and not v.padding),
        default=0,
    )
    multi = (draft.kind == "mtp" and len(plans) > 1 and draft.execution_mode != "cyclic_nextn"
             and (draft.execution_mode == "multi_module_mtp" or n_predict > 1 or max(configured, global_steps) > 1))
    modular = len(plans) > 1 and (draft.execution_mode == "cyclic_nextn" or multi)
    all_layers = frozenset(range(len(plans)))

    def layers_at(step: int) -> frozenset[int]:
        return frozenset((step % len(plans),)) if modular else all_layers

    for replica, views in batches:
        active = tuple(v for v in views if not v.padding and v.q_len > 0)
        proposing = tuple(v for v in active if v.phase == "decode" and widths[replica][v.request_id] > 0)
        preparing = tuple(v for v in active if method and v.phase == "prefill" and v.draft_prepare)
        if proposing:
            if draft.kind == "dflash":
                sequences = tuple((v.context, widths[replica][v.request_id]) for v in proposing)
                yield DraftCall(replica, draft, "draft0", "decode", sequences, all_layers, "proposals")
            else:
                yield from _serial_decode_calls(
                    replica, proposing, global_steps if runtime.parallel.ep > 1
                    else max(widths[replica][v.request_id] for v in proposing),
                    draft, multi, cap, layers_at,
                )
        if preparing:
            sequences = tuple(
                (min(v.context, max(0, cap - v.q_len)) if cap else v.context, v.q_len) for v in preparing
            )
            bootstrap = tuple(v for v in preparing if v.samples and widths[replica][v.request_id] > 0)
            steps = (
                max((widths[replica][v.request_id] for v in bootstrap), default=0)
                if replica in scheduled and draft.kind != "dflash" else 0
            )
            yield DraftCall(replica, draft, "draft_prefill", "prefill", sequences, layers_at(0),
                            "draft_ready" if steps <= 1 else "", Slot.of(len(bootstrap)) if steps == 1 else EMPTY_SLOT)
            for step in range(1, steps):
                sequences = tuple(
                    (min(history, max(0, cap - 1)) if cap else history, 1)
                    for v in bootstrap for history in (v.context + v.q_len + step - 1,)
                )
                yield DraftCall(replica, draft, f"draft_prefill_step{step}", "decode", sequences, layers_at(step),
                                "draft_ready" if step + 1 == steps else "", Slot.of(len(bootstrap)))


def _serial_decode_calls(
    replica: int, views: tuple[RequestView, ...], steps: int, draft: DraftSpec,
    multi: bool, cap: int, layers_at: Callable[[int], frozenset[int]],
) -> Iterator[DraftCall]:
    for step in range(steps):
        sequences = []
        for view in views:
            query = view.verify_query_len if step == 0 or multi else 1
            history = view.context if step == 0 or multi else view.context + (
                view.draft_advanced_tokens or view.verify_query_len
            ) + step - 1
            sequences.append((min(history, max(0, cap - query)) if cap else history, query))
        yield DraftCall(replica, draft, f"draft{step}", "decode", tuple(sequences), layers_at(step),
                        "proposals" if step + 1 == steps else "")


def scheduled_call_outputs(
    model: ModelSpec, plans: tuple[LayerPlan, ...], stages: tuple[int, ...], layers: frozenset[int],
    parallel: ParallelSpec, chunk: int, request: StepRequest, schedule_rows: tuple[DraftCall, ...],
) -> Iterator[PublishedExitObligation]:
    def output(replica: int, owner: str, port: str, dtype: DTypeCode, shape: tuple[int, ...]) -> PublishedExitObligation:
        return PublishedExitObligation(NodeId(call_exit_id((replica, owner), port)), PortName(port), dtype, shape)

    by_replica: dict[int, list[DraftCall]] = {}
    for call in schedule_rows:
        by_replica.setdefault(call.replica, []).append(call)
    for replica, views in _request_batches(request):
        active = tuple(v for v in views if not v.padding and v.q_len > 0)
        rows = sum(v.q_len for v in views if v.phase == "prefill")
        if chunk == 32 and parallel.pcp == 1 and rows and model.activation_dtype == "bf16":
            for layer in sorted(layers.intersection(range(len(plans)))):
                plan = plans[layer]
                if plan.attention != "gdn":
                    continue
                keys = ceil((plan.linear_key_heads or plan.linear_heads) / parallel.tp)
                heads = ceil((plan.linear_value_heads or plan.linear_heads) / parallel.tp)
                width = plan.linear_key_head_dim or plan.linear_head_dim
                for port, dtype, shape in (
                    ("q_hat", DTypeCode.BF16, (1, rows, keys, width)),
                    ("k_hat", DTypeCode.BF16, (1, rows, keys, width)),
                    ("q_rstd", DTypeCode.FP32, (1, keys, rows)),
                    ("k_rstd", DTypeCode.FP32, (1, keys, rows)),
                    ("A", DTypeCode.BF16, (1, heads, rows, chunk)),
                    ("g_cumsum", DTypeCode.FP32, (1, rows, heads)),
                ):
                    yield output(replica, f"s{stages[layer]}.l{layer}.{port}_caller_copy", port, dtype, shape)
        if request.scope == "model" and any(v.draft_proposal_tokens for v in active):
            logit_rows = sum(v.verify_query_len if v.phase == "decode" else 1 for v in active if v.samples)
            if logit_rows:
                yield output(replica, "accept", "acceptance", DTypeCode.FP32, (logit_rows, 1))
        for call in by_replica.get(replica, ()):
            draft = call.draft
            vocab = draft.vocab_size or model.vocab_size
            expands_vocab = draft.kind in {"eagle", "eagle3"} and vocab < model.vocab_size
            logits_dtype = DTypeCode.FP32 if expands_vocab else DTypeCode(draft.activation_dtype)
            logits_width = model.vocab_size if expands_vocab else vocab
            if call.publication == "proposals":
                rows = sum(query for _, query in call.sequences) if draft.kind == "dflash" else len(call.sequences)
                yield output(replica, "", "proposals", logits_dtype, (rows, logits_width))
            elif call.publication == "draft_ready" and draft.kind == "dflash":
                yield output(replica, "", "draft_ready", DTypeCode.BOOL, (0,))
            elif call.publication == "draft_ready" and call.bootstrap_logit_rows.present:
                yield output(replica, "", "draft_ready", logits_dtype, (call.bootstrap_logit_rows.value * logits_width,))
            elif call.publication == "draft_ready":
                yield output(replica, "", "draft_ready", DTypeCode(draft.activation_dtype),
                             (sum(query for _, query in call.sequences) * draft.hidden_size,))


def draft_state_geometry(
    model: ModelSpec, draft: Slot[DraftSpec], geometry: StateGeometry,
) -> tuple[ModelSpec, StateGeometry]:
    if draft.present:
        kind = draft.value.kind
        aux = model.auxiliary.value_or(AuxiliarySpec())
        selected = replace(aux, mtp=draft)
        if kind == "dspark":
            selected = replace(selected, dspark=draft)
        model = replace(model, auxiliary=Slot.of(selected))
        capped: list[tuple[int, int]] = []
        for history, query in geometry.sequences:
            end = _effective_draft_sequence_tokens(model, kind, history + query, geometry.runtime)
            written = min(query, end)
            capped.append((end - written, written))
        parallel = _draft_cache_parallel(model, geometry.parallel, kind, interleave=geometry.block, block_size=geometry.block)
        geometry = replace(geometry, parallel=parallel, sequences=tuple(capped))
        model = _draft_cache_model(model, kind, geometry.runtime)
    return model, geometry


def bind_state_effects(
    nodes: list[LogicalOpNode], replica: int, model: ModelSpec, component: StepComponent, plans: tuple[LayerPlan, ...],
    stages: tuple[int, ...], layers: frozenset[int], draft: Slot[DraftSpec],
    geometry: StateGeometry, folded_mqsmla: bool,
    owners: dict[tuple[int, StateObligationPlane], int],
    readers: dict[tuple[int, str], int],
    bindings: dict[int, list[DirectedInputBinding]],
) -> Iterator[LogicalStateEffect]:
    if component in {"vision_encoder", "dit_backbone"}:
        return
    model, geometry = draft_state_geometry(model, draft, geometry)
    measures = state_measures(model, plans, layers, geometry, folded_mqsmla=folded_mqsmla)
    for binding in state_operands(
        component, plans, stages, layers, geometry, replica, measures,
    ):
        key = binding.consumer_layer_exec_idx.value, binding.consumer_port.value
        reader = readers.get(key)
        if key[1] == "dsa_index":
            carrier = owners.get((key[0], "dsa_index"))
            if carrier is not None and is_dsa_index_carry(nodes[carrier]):
                reader = carrier
        if reader is not None:
            bindings.setdefault(reader, []).append(binding)
    for layer in sorted(layers):
        plan = plans[layer]
        for plane, measure in measures[layer].items():
            if (owner := owners.get((layer, plane))) is not None:
                node = nodes[owner]
                native = native_layer_id(plan)
                if node.native_layer_id.entries != (native,):
                    nodes[owner] = replace(node, native_layer_id=Slot.of(native))
                yield ((replica, node.op_id), native, plane, measure.resident, measure.write,
                       geometry.version, geometry.version + 1)
