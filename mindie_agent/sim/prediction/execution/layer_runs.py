# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contiguous homogeneous layer-run identification and reuse programs.

[Role]
  Identify maximal contiguous runs of structurally identical body layers and
  bind one canonical layer template to its original operator occurrences.  A
  run never re-implements graph execution: reusable occurrences stay ordinary
  ``Program`` objects owned by the caller's Engine, and a ``LayerRunProgram``
  only sequences them under one explicit binding plan.

[Invariants]
  * A run key includes the ordered physical operator keys, internal dependency
    and stream topology, entry/exit ports, state ownership/effects, recipe and
    capture boundaries, complete collective cohort and stage placement.
  * Mandatory cuts are never folded across: dense<->MoE, GDN/KDA<->DSA/MLA/GQA,
    cache/indexer/compressor ownership changes, PLE or attention-residual bank
    geometry changes, PP stage boundaries, draft/MTP boundaries, quantization
    changes and capture/submission contract changes.
  * Template reuse executes every occurrence through the Engine; this module
    never multiplies a duration.  Time skipping requires an Engine-certified
    repeated frontier and is refused otherwise.
  * ``compact`` reports keep their per-operator/per-layer identities; the run
    summary is an additional projection, not a replacement.

[Timeouts & Locks]
  Pure bounded inspection of already-lowered operators and optional plans.

[Side-Effect Policy]
  No I/O, no Engine mutation and no global state.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence, Sized
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Generic, NotRequired, TypedDict, TypeVar

from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import StreamPlan
from mindie_agent.sim.schema.step import LayerCohortPlan, LayerCohortSpec
from mindie_agent.sim.schema.workload import RequestView

from ..program.implementation_audit import capture_segment_key

if TYPE_CHECKING:
    from ..evaluation import EvaluationContext, ExecutionProgramSelection
    from ..graph_analysis import (
        _ExecutionSummary,
        _GraphResult,
        _LayerDelta,
        _ResourceRow,
        _StepWindow,
        _TimelineRow,
        _WireValue,
    )
    from ..program.binding import Recipe
    from ..runtime.contracts import Event
    from ..runtime.engine import Engine
    from ..runtime.host_submission import StarsDescriptorQueue
    from ..runtime.stage import Program, ProgramRuntime

    _ProgramSelection = ExecutionProgramSelection | Mapping[str, Recipe]
    _CohortReplay = tuple[_GraphResult, dict[int, tuple[OpSpec, ...]], dict[str, str]]
    _CohortAttempt = tuple[Slot[_CohortReplay], bool, frozenset[str]]

_LayerKey = tuple[str, int]
_PhysicalKey = tuple[Hashable, ...]
_StagedPhysicalKey = tuple[int, _PhysicalKey]
_DiffPair = tuple[_StagedPhysicalKey, _StagedPhysicalKey]
_LayerStructure = tuple[dict[str, int], tuple[tuple[int, ...], ...], tuple[int, ...], tuple[int, ...]]
# The step schema uses frozen JSON values. Restrict the signature to its hashable forms.
_CohortValue = bool | int | float | str | JsonNull | tuple["_CohortValue", ...]
_CohortSignature = tuple[_CohortValue, ...]
_ModelFields = tuple[tuple[str, JsonValue], ...]
_StarsQueueState = tuple[int, int, int, tuple[int, ...]]
_T = TypeVar("_T", covariant=True)
_Bound = TypeVar("_Bound")

MIN_RUN_LENGTH = 2
COHORT_MIN_STEADY_GROUP_LENGTH = 3
DEFAULT_COHORT_CACHE_LIMIT = 1024
NS_PER_MS = 1_000_000.0
COHORT_MIN_BODY_LAYERS = 6
COHORT_CROSS_LAYER_OVERLAP_EPS_MS = 1e-9
_CROSS_DP_GROUP_AXES = frozenset({"ep", "local_tp", "cp", "dcp_dp", "dcp_a2a"})
_NON_BODY_OP_PREFIXES = ("draft", "final.", "lm_head", "vocab", "embed", "sample", "spec_")
_NON_BODY_FAMILIES = frozenset({"speculative_acceptance", "embedding", "lm_head", "vocab_logits"})
_MAIN_COMPUTE_STREAMS = frozenset({"", "main", "compute"})
_QUANT_LAYER_TOKEN_RE = re.compile(r"((?:layers|layer|blocks|h)[._])(\d+)([._]|$)")
_SEQ_DRAFT_LAYER_RE = re.compile(r"^(draft(?:\d+|_prefill)\.s\d+)\.l(\d+)\.")
ABSENT = ("absent",)
LAYER_DELTA = "layer_delta"
NATIVE_LAYER_DELTA = "native_layer_delta"
SEGMENT_DELTA = "seg_delta"


def _pair_name(pair: tuple[str, _T]) -> str:
    return pair[0]


def _relative(value: int, index: int) -> tuple[str] | tuple[str, int]:
    """Labelled layer delta, distinguishing ``absent`` from ``owner == 0``."""
    if value < 0:
        return ABSENT
    return (LAYER_DELTA, value - index)


def _plan_template(plan: LayerPlan) -> _PhysicalKey:
    # Owner zero is a real layer, distinct from an absent owner.
    index = plan.index
    return (
        plan.attention,
        plan.ffn,
        plan.q_lora_rank,
        plan.kv_lora_rank,
        plan.qk_nope_head_dim,
        plan.qk_rope_head_dim,
        plan.v_head_dim,
        plan.num_heads,
        plan.num_kv_heads,
        plan.head_dim,
        plan.window,
        plan.compress_ratio,
        plan.indexer,
        plan.indexer_type,
        plan.num_experts,
        plan.top_k,
        plan.moe_intermediate_size,
        plan.num_shared_experts,
        plan.shared_intermediate_size,
        plan.intermediate_size,
        plan.router_input_size,
        plan.router_mode,
        plan.qk_norm,
        plan.q_output_gate_kind,
        plan.q_gate_projection,
        plan.k_eq_v,
        plan.residual_block_size,
        plan.engram,
        plan.hyper_connections,
        plan.hc_mult,
        plan.hc_lowrank,
        plan.hc_sinkhorn_iters,
        plan.scope,
        plan.cache_kind,
        plan.compressor_kind,
        plan.compressor_width,
        plan.index_topk,
        plan.index_heads,
        plan.index_dim,
        plan.index_input,
        plan.index_kpool,
        _relative(plan.kv_owner_layer_id, index),
        _relative(plan.index_k_owner_layer_id, index),
        _relative(plan.topk_owner_layer_id, index),
        _relative(plan.candidate_source_layer_id, index),
        _relative(plan.index_source_layer_id, index),
        (NATIVE_LAYER_DELTA, plan.native_layer_id - index),
    )


def _segment_signature(op: OpSpec, base_segment: Slot[CaptureSegmentKey]) -> _PhysicalKey:
    """Use a relative ordinal within an invocation when matching repeat layers."""
    segment = capture_segment_key(op)
    if segment is None:
        return (ABSENT,)
    identity = (segment.capture_pool_key, segment.graph_invocation_id)
    if base_segment.present:
        base = base_segment.value
        if identity == (base.capture_pool_key, base.graph_invocation_id):
            return (SEGMENT_DELTA, *identity, segment.local_segment_ordinal - base.local_segment_ordinal)
    return (SEGMENT_DELTA, *identity, segment.local_segment_ordinal)


def _first_layer_segment(ops: Sequence[OpSpec]) -> Slot[CaptureSegmentKey]:
    for op in ops:
        if (segment := capture_segment_key(op)) is not None:
            return Slot.of(segment)
    return EMPTY_SLOT


def _op_run_key(op: OpSpec, plan: Slot[LayerPlan], base_segment: Slot[CaptureSegmentKey]) -> _PhysicalKey:
    from mindie_agent.sim.prediction.program.physical_key import physical_key
    abi = op.precision_abi
    sched = op.owner_schedule
    # physical_key already normalizes occurrence references relative to this
    # operator, so identical layers produce the same ordered key sequence.
    return (
        op.stage,
        op.stream,
        op.dtype,
        _plan_template(plan.value) if plan.present else (),
        op.capture_replay.graph_captured.value_or(False),
        _segment_signature(op, base_segment),
        abi.value.abi_signature if abi.present else "",
        (sched.value.tiling_strategy, sched.value.active_owners, sched.value.work_tiles) if sched.present else (),
        physical_key(op),
    )


def layer_templates(ops: Sequence[OpSpec],
                    plans: None | Sequence[LayerPlan] = None) -> tuple[tuple[_PhysicalKey, ...], ...]:
    """Ordered per-layer run keys, preserving declared operator order."""
    by_layer: dict[int, list[OpSpec]] = {}
    order: list[int] = []
    for op in ops:
        layer = op.layer
        if layer < 0:
            continue
        if layer not in by_layer:
            by_layer[layer] = []
            order.append(layer)
        by_layer[layer].append(op)
    plan_for = {plan.index: Slot.of(plan) for plan in plans or ()}
    templates: list[tuple[_PhysicalKey, ...]] = []
    for layer in order:
        layer_ops = by_layer[layer]
        segment = _first_layer_segment(layer_ops)
        plan = plan_for.get(layer, EMPTY_SLOT)
        templates.append(tuple(_op_run_key(op, plan, segment) for op in layer_ops))
    return tuple(templates)


def _run_cut(
    previous: tuple[_PhysicalKey, ...], current: tuple[_PhysicalKey, ...],
    plan_previous: Slot[LayerPlan], plan_current: Slot[LayerPlan],
) -> bool:
    if previous != current:
        return True
    if not plan_previous.present or not plan_current.present:
        return False
    return _plan_template(plan_previous.value) != _plan_template(plan_current.value)


@dataclass(frozen=True)
class LayerRun:
    """One contiguous run of identical layer templates."""

    start: int
    count: int
    key: tuple[_PhysicalKey, ...]
    layers: tuple[int, ...]

    @property
    def stop(self) -> int:
        return self.start + self.count


def homogeneous_layer_runs(ops: Sequence[OpSpec],
                           plans: None | Sequence[LayerPlan] = None) -> tuple[LayerRun, ...]:
    """Identify maximal contiguous homogeneous runs over lowered body layers."""
    templates = layer_templates(ops, plans)
    if not templates:
        return ()
    layers = list({op.layer: None for op in ops if op.layer >= 0})
    plan_for = {plan.index: Slot.of(plan) for plan in plans or ()}
    runs: list[LayerRun] = []
    start, key = 0, templates[0]
    for position in range(1, len(templates)):
        if _run_cut(
            templates[position - 1], templates[position],
            plan_for.get(layers[position - 1], EMPTY_SLOT),
            plan_for.get(layers[position], EMPTY_SLOT),
        ):
            runs.append(LayerRun(start, position - start, key,
                                 tuple(layers[start:position])))
            start, key = position, templates[position]
    runs.append(LayerRun(start, len(templates) - start, key, tuple(layers[start:])))
    return tuple(run for run in runs if run.count >= MIN_RUN_LENGTH)


@dataclass(frozen=True, slots=True)
class _StateCount:
    name: str
    count: int


@dataclass(frozen=True, slots=True)
class _StateVersions:
    name: str
    versions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _StarsState:
    scope: str
    state: int | _StarsQueueState


@dataclass(frozen=True, slots=True)
class ExecutionStateSnapshot:
    """Full live-Engine state fingerprint across a layer transition boundary."""

    l2_residency: tuple[_StateCount, ...] = ()
    l2_dirty: tuple[str, ...] = field(default_factory=tuple)
    stream_tail_offsets_ns: tuple[_StateCount, ...] = ()
    bank_state: tuple[JsonField, ...] = ()
    owner_queues: tuple[_StateCount, ...] = ()
    queue_credits: tuple[_StateCount, ...] = ()
    state_versions: tuple[_StateVersions, ...] = ()
    active_allocations: tuple[_StateCount, ...] = ()
    stars_state: tuple[_StarsState, ...] = ()

    @classmethod
    def capture(
        cls,
        engine: Engine,
        *,
        stream_tails_ms: None | Mapping[str, float] = None,
        bank_state: Mapping[str, JsonValue] | Sequence[tuple[str, JsonValue]] = (),
        owner_queues: Mapping[str, int] | Sequence[tuple[str, int]] = (),
        queue_credits: Mapping[str, int] | Sequence[tuple[str, int]] = (),
        stars_queues: None | Mapping[Hashable, Sequence[tuple[int, StarsDescriptorQueue]]] = None,
    ) -> ExecutionStateSnapshot:
        now_ns = round(engine.now * NS_PER_MS)
        l2_res = tuple(sorted(
            (key, len(domain) if isinstance(domain, Sized) else int(bool(domain)))
            for key, domain in engine.cache_domains.items()
        ))
        l2_dirty = tuple(sorted(engine.dirty_resource_components))
        stream_offsets = tuple(sorted(
            (stream, max(0, round(time * NS_PER_MS) - now_ns))
            for stream, time in (stream_tails_ms or {}).items()
        ))
        bank_items = tuple(sorted(
            bank_state.items() if isinstance(bank_state, Mapping) else bank_state,
            key=_pair_name,
        ))
        oq_items = tuple(sorted(owner_queues.items() if isinstance(owner_queues, Mapping) else owner_queues))
        # HostCursor does not declare credits. Callers can supply actual FIFO credits.
        qc_source = queue_credits or tuple((key, 0) for key in engine.host_fifos)
        qc_items = tuple(sorted(qc_source.items() if isinstance(qc_source, Mapping) else qc_source))
        versions = tuple(sorted((key, tuple(value)) for key, value in engine.state_versions.items()))
        allocs = tuple(sorted((key, int(value)) for key, value in engine.allocated.items() if int(value) > 0))
        stars_items: list[tuple[str, int | _StarsQueueState]] = []
        if stars_queues:
            seen_q: set[int] = set()
            for entries in stars_queues.values():
                for _die_rank, queue in entries:
                    if id(queue) in seen_q:
                        continue
                    seen_q.add(id(queue))
                    credits_used = round(engine.allocated.get(queue.credit_pool, 0.0))
                    lane_busy_ns = tuple(
                        round(engine.busy_ms.get(lane, 0.0) * NS_PER_MS) for lane in queue.lane_names
                    )
                    stars_items.append((
                        str(queue.scope_key),
                        (len(queue._active_records), credits_used, len(queue._replay_first_charged), lane_busy_ns),
                    ))
        else:
            stars_items.extend(
                (resource, round(busy_ms * NS_PER_MS))
                for resource, busy_ms in engine.busy_ms.items()
                if "stars:" in resource
            )
        stars_items.sort(key=_pair_name)
        return cls(
            l2_residency=tuple(_StateCount(name, value) for name, value in l2_res),
            l2_dirty=l2_dirty,
            stream_tail_offsets_ns=tuple(_StateCount(name, value) for name, value in stream_offsets),
            bank_state=tuple(JsonField.snapshot(name, value) for name, value in bank_items),
            owner_queues=tuple(_StateCount(name, value) for name, value in oq_items),
            queue_credits=tuple(_StateCount(name, value) for name, value in qc_items),
            state_versions=tuple(_StateVersions(name, value) for name, value in versions),
            active_allocations=tuple(_StateCount(name, value) for name, value in allocs),
            stars_state=tuple(_StarsState(name, value) for name, value in stars_items),
        )


@dataclass(frozen=True)
class TransitionEquivalenceProof:
    """Mechanical proof that repeating a layer transition preserves full Engine state."""

    before_state: ExecutionStateSnapshot
    after_state: ExecutionStateSnapshot
    cycle_delta_ns: int
    correspondence: tuple[tuple[Hashable, Hashable], ...] = ()
    verified_by: str = "engine_frontier_equivalence"

    def __post_init__(self) -> None:
        if self.before_state != self.after_state:
            raise ModelingError("layer_run_state_equivalence_failed")
        if isinstance(self.cycle_delta_ns, bool) or not isinstance(self.cycle_delta_ns, int) or self.cycle_delta_ns < 0:
            raise ModelingError("layer_run_cycle_delta_invalid")

    @property
    def is_valid(self) -> bool:
        return self.before_state == self.after_state and self.cycle_delta_ns >= 0


class CompiledCohortProgramCache(Generic[_T]):
    """Bounded LRU cache compiling structural cohort programs once per execution context."""

    def __init__(self, max_entries: int = DEFAULT_COHORT_CACHE_LIMIT) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[Hashable, _T] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get_or_compile(self, key: Hashable, compiler: Callable[[], _T]) -> _T:
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key]
        self.misses += 1
        compiled = compiler()
        self._store[key] = compiled
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
            self.evictions += 1
        return compiled

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


@dataclass(frozen=True)
class LayerRunProgram:
    """Sequential execution of one run's caller-prepared occurrence programs.

    Template reuse always executes every occurrence on the live Engine.  Time
    skipping requires an explicit ``TransitionEquivalenceProof`` certifying
    full execution-state equivalence (L2 residency/dirty, stream tails, bank
    state, owner queues, queue credits, state versions, and allocations);
    otherwise construction refuses instead of inventing ``duration x count``.
    """

    run: LayerRun
    occurrences: tuple[Program, ...]
    skip_authorized: bool = False
    certification: None | TransitionEquivalenceProof = None

    def __post_init__(self) -> None:
        if len(self.occurrences) != self.run.count:
            raise ModelingError(
                "layer_run_occurrence_count_mismatch:"
                f"{len(self.occurrences)}!={self.run.count}")
        if self.skip_authorized and (self.certification is None or not self.certification.is_valid):
            raise ModelingError("layer_run_time_skip_requires_engine_certification")

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        event = ready
        for position, program in enumerate(self.occurrences):
            event = program.start(engine, f"{name}:l{position}", event, owner=owner)
        return event


@dataclass(frozen=True)
class CohortOccurrenceBinding:
    """One native layer or tail occurrence bound in original execution order."""

    occurrence_index: int
    native_layer_id: int
    template_key: Hashable
    context_key: Hashable
    is_final_tail: bool = False


def replay_ordered_cohort(
    bindings: Sequence[CohortOccurrenceBinding],
    *,
    compile_template: Callable[[CohortOccurrenceBinding], _T],
    bind_occurrence: None | Callable[[_T, CohortOccurrenceBinding], _Bound] = None,
    cache: None | CompiledCohortProgramCache[_T] = None,
) -> tuple[_T | _Bound, ...]:
    """Compile each distinct structural cohort once and emit real ordered occurrences."""
    active_cache = cache if cache is not None else CompiledCohortProgramCache()
    programs: list[_T | _Bound] = []
    for binding in bindings:
        compiled = active_cache.get_or_compile(
            (binding.template_key, binding.context_key), partial(compile_template, binding),
        )
        programs.append(bind_occurrence(compiled, binding) if bind_occurrence is not None else compiled)
    return tuple(programs)


def run_summary(runs: Sequence[LayerRun]) -> dict[str, JsonValue]:
    """Structural projection of identified runs; not a second duration."""
    return {
        "runs": [
            {"start": run.start, "count": run.count, "layers": list(run.layers)}
            for run in runs
        ],
        "folded_layers": sum(run.count for run in runs),
        "templates": len({run.key for run in runs}),
        "basis": "structural_layer_template_reuse_not_duration_multiplication",
    }


def bind_run_programs(run: LayerRun,
                      lower: Callable[[int], Program]) -> LayerRunProgram:
    """Lower each original occurrence through the caller's Program factory."""
    return LayerRunProgram(
        run=run, occurrences=tuple(lower(layer) for layer in run.layers))






def _stage_counts_for_case(case: Case) -> tuple[int, ...]:
    pp = max(1, case.runtime.parallel.pp)
    n_layers = len(case.model.layer_plans)
    part = case.runtime.pp_layer_partition.value_or(())
    if len(part) == pp and sum(part) == n_layers:
        return part
    base, rem = divmod(n_layers, pp)
    return tuple(base + (1 if s < rem else 0) for s in range(pp))


def _freeze_quant_sig(val: JsonValue | FrozenJsonValue) -> _CohortValue:
    if isinstance(val, (dict, FrozenJsonMapping)):
        return tuple(sorted((str(k), _freeze_quant_sig(v)) for k, v in val.items()))
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_quant_sig(v) for v in val)
    return repr(val)


def _lookup_layer_override_sig(
    overrides: JsonValue | FrozenJsonValue, layer_idx: int, native_layer_id: int,
) -> Slot[_CohortValue]:
    if not isinstance(overrides, (dict, FrozenJsonMapping)):
        return EMPTY_SLOT
    layers = overrides.get("layers")
    layers_map = layers if isinstance(layers, (dict, FrozenJsonMapping)) else overrides
    layer_value = _layer_override(layers_map, layer_idx)
    if layer_value.present:
        return layer_value
    native_map = overrides.get("native_layers")
    if isinstance(native_map, (dict, FrozenJsonMapping)) and native_layer_id >= 0:
        return _layer_override(native_map, native_layer_id)
    return EMPTY_SLOT


def _layer_override(
    overrides: Mapping[str, JsonValue | FrozenJsonValue], index: int,
) -> Slot[_CohortValue]:
    key = str(index)
    value = overrides.get(key)
    if value is not None:
        return Slot.of(_freeze_quant_sig(value))
    # Existing model metadata may use integer keys. Prefer the canonical
    # string key if both spellings occur.
    for candidate, value in overrides.items():
        if str(candidate) == key and value is not None:
            return Slot.of(_freeze_quant_sig(value))
    return EMPTY_SLOT


def _layer_quant_signature(
    quant: Slot[QuantSpec],
    layer_idx: int,
    *,
    native_layer_id: int,
    model_fields: _ModelFields,
) -> _CohortSignature:
    """Per-layer quant exclusion/override signature normalized to the layer token."""
    target = str(layer_idx)
    exclusions: list[str] = []
    overrides: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    lqo_entries: list[_CohortValue] = []
    if quant.present:
        spec = quant.value
        for token in spec.exclusions:
            match = _QUANT_LAYER_TOKEN_RE.search(token)
            if match is not None and match.expand(r"\2") == target:
                exclusions.append(_QUANT_LAYER_TOKEN_RE.sub(r"\1*\3", token))
        for token, val in spec.category_overrides:
            match = _QUANT_LAYER_TOKEN_RE.search(token)
            if match is not None and match.expand(r"\2") == target:
                norm = _QUANT_LAYER_TOKEN_RE.sub(r"\1*\3", token)
                overrides.append((norm, (("value", repr(val)),)))
        if spec.layer_quant_overrides:
            entry = _lookup_layer_override_sig(spec.layer_quant_overrides_dict(), layer_idx, native_layer_id)
            lqo_entries.extend(entry.entries)
    model_overrides = next(
        (value for key, value in reversed(model_fields) if key == "layer_quant_overrides"),
        JsonNull.NULL,
    )
    model_entry = _lookup_layer_override_sig(model_overrides, layer_idx, native_layer_id)
    if model_entry.present and model_entry.value not in lqo_entries:
        lqo_entries.append(model_entry.value)
    if not exclusions and not overrides and not lqo_entries:
        return ()
    base = (tuple(sorted(set(exclusions))), tuple(sorted(set(overrides))))
    return (*base, tuple(lqo_entries)) if lqo_entries else base


def _slot_signature(value: Slot[float]) -> _CohortValue:
    return ("slot", value.value) if value.present else JsonNull.NULL


def _cohort_layer_signature(
    plan: LayerPlan,
    stage: int,
    *,
    cand_producers: frozenset[int],
    quant: Slot[QuantSpec],
    model_fields: _ModelFields,
) -> _CohortSignature:
    idx = plan.index
    native_id = plan.native_layer_id
    cand_src = plan.candidate_source_layer_id
    idx_src = plan.index_source_layer_id
    kv_own = plan.kv_owner_layer_id
    idx_own = plan.index_k_owner_layer_id
    topk_own = plan.topk_owner_layer_id
    field_sig: tuple[tuple[str, _CohortValue], ...] = (
        ("attention", plan.attention),
        ("ffn", plan.ffn),
        ("compress_ratio", plan.compress_ratio),
        ("indexer", plan.indexer),
        ("window", plan.window),
        ("num_heads", plan.num_heads),
        ("num_kv_heads", plan.num_kv_heads),
        ("head_dim", plan.head_dim),
        ("q_lora_rank", plan.q_lora_rank),
        ("kv_lora_rank", plan.kv_lora_rank),
        ("qk_nope_head_dim", plan.qk_nope_head_dim),
        ("qk_rope_head_dim", plan.qk_rope_head_dim),
        ("v_head_dim", plan.v_head_dim),
        ("intermediate_size", plan.intermediate_size),
        ("num_experts", plan.num_experts),
        ("top_k", plan.top_k),
        ("moe_intermediate_size", plan.moe_intermediate_size),
        ("num_shared_experts", plan.num_shared_experts),
        ("linear_heads", plan.linear_heads),
        ("linear_head_dim", plan.linear_head_dim),
        ("conv_kernel", plan.conv_kernel),
        ("state_bytes", plan.state_bytes),
        ("mtp", plan.mtp),
        ("architecture", plan.architecture),
        ("indexer_type", plan.indexer_type),
        ("indexer_kind", plan.indexer_kind),
        ("candidate_filter", plan.candidate_filter),
        ("o_lora_rank", plan.o_lora_rank),
        ("o_groups", plan.o_groups),
        ("mla_variant", plan.mla_variant),
        ("mla_output_gate", plan.mla_output_gate),
        ("mla_qkv_a_gate_fused", plan.mla_qkv_a_gate_fused),
        ("mla_use_nope", plan.mla_use_nope),
        ("index_share_for_mtp_iteration", plan.index_share_for_mtp_iteration),
        ("q_output_gate", plan.q_output_gate),
        ("q_output_gate_kind", plan.q_output_gate_kind),
        ("q_gate_projection", plan.q_gate_projection),
        ("noncausal_attention", plan.noncausal_attention),
        ("expert_latent_size", plan.expert_latent_size),
        ("expert_latent_norm_position", plan.expert_latent_norm_position),
        ("router_input_size", plan.router_input_size),
        ("router_mode", plan.router_mode),
        ("router_dtype", plan.router_dtype),
        ("router_output_dtype", plan.router_output_dtype),
        ("router_precast_weight_copy", plan.router_precast_weight_copy),
        ("router_norm_topk", plan.router_norm_topk),
        ("router_groups", plan.router_groups),
        ("router_group_topk", plan.router_group_topk),
        ("shared_intermediate_size", plan.shared_intermediate_size),
        ("shared_expert_gate", plan.shared_expert_gate),
        ("linear_key_heads", plan.linear_key_heads),
        ("linear_key_head_dim", plan.linear_key_head_dim),
        ("linear_value_heads", plan.linear_value_heads),
        ("packed_input_projection", plan.packed_input_projection),
        ("gate_rank", plan.gate_rank),
        ("projection_dtype", plan.projection_dtype),
        ("conv_width", plan.conv_width),
        ("recurrent_state_elements", plan.recurrent_state_elements),
        ("recurrent_state_dtype", plan.recurrent_state_dtype),
        ("kda_gate_lower_bound", _slot_signature(plan.kda_gate_lower_bound)),
        ("conv_state_elements", plan.conv_state_elements),
        ("conv_state_dtype", plan.conv_state_dtype),
        ("kv_cache_elements", plan.kv_cache_elements),
        ("owns_long_kv", plan.owns_long_kv),
        ("owns_index_k", plan.owns_index_k),
        ("owns_topk", plan.owns_topk),
        ("owns_candidate_blocks", plan.owns_candidate_blocks),
        ("index_source_status", plan.index_source_status),
        ("engram", plan.engram),
        ("hyper_connections", plan.hyper_connections),
        ("hc_mult", plan.hc_mult),
        ("hc_sinkhorn_iters", plan.hc_sinkhorn_iters),
        ("hc_lowrank", plan.hc_lowrank),
        ("hc_final_collapse", plan.hc_final_collapse),
        ("residual_block_size", plan.residual_block_size),
        ("scope", plan.scope),
        ("cache_kind", plan.cache_kind),
        ("compressor_kind", plan.compressor_kind),
        ("compressor_width", plan.compressor_width),
        ("compressor_state_rows", plan.compressor_state_rows),
        ("compressor_norm_dtype", plan.compressor_norm_dtype),
        ("index_input", plan.index_input),
        ("index_query_per_layer", plan.index_query_per_layer),
        ("index_heads", plan.index_heads),
        ("index_dim", plan.index_dim),
        ("index_topk", plan.index_topk),
        ("index_kpool", plan.index_kpool),
        ("index_kpool_compress", plan.index_kpool_compress),
        ("index_kpool_always_select_tail", plan.index_kpool_always_select_tail),
        ("candidate_block_size", plan.candidate_block_size),
        ("candidate_topk_blocks", plan.candidate_topk_blocks),
        ("qk_norm", plan.qk_norm),
        ("ffn_activation", plan.ffn_activation),
        ("swiglu_limit", plan.swiglu_limit),
        ("swiglu_shared_limit", plan.swiglu_shared_limit),
        ("swiglu_alpha", plan.swiglu_alpha),
        ("swiglu_beta", plan.swiglu_beta),
        ("activation_situ_beta", plan.activation_situ_beta),
        ("activation_situ_linear_beta", _slot_signature(plan.activation_situ_linear_beta)),
        ("routed_scaling_factor", plan.routed_scaling_factor),
        ("router_noaux_tc", plan.router_noaux_tc),
        ("k_eq_v", plan.k_eq_v),
        ("kda_batch_chunk_norm", plan.kda_batch_chunk_norm),
        ("zero_expert_num", plan.zero_expert_num),
        ("has_sandwich_norm", plan.has_sandwich_norm),
        ("norm_unit_offset", plan.norm_unit_offset),
        ("v_norm", plan.v_norm),
        ("gdn_layout", plan.gdn_layout),
    )
    return (
        stage,
        field_sig,
        (kv_own >= 0, kv_own == idx),
        (idx_own >= 0, idx_own == idx),
        (topk_own >= 0, topk_own == idx),
        idx in cand_producers,
        cand_src >= 0,
        (idx_src >= 0, idx_src == idx),
        _layer_quant_signature(quant, idx, native_layer_id=native_id, model_fields=model_fields),
    )


def discover_layer_cohorts(case: Case) -> LayerCohortPlan:
    """Group native body layers into structural cohorts without mutating ``model.layers``."""
    model = case.model
    plans = model.layer_plans
    stage_counts = _stage_counts_for_case(case)
    layer_stage = [s for s, cnt in enumerate(stage_counts) for _ in range(cnt)]
    cand_producers = frozenset(
        lp.candidate_source_layer_id
        for lp in plans
        if lp.candidate_source_layer_id >= 0
    )
    groups: OrderedDict[_CohortSignature, list[tuple[int, LayerPlan]]] = OrderedDict()
    for lp in plans:
        idx = int(lp.index)
        st = layer_stage[idx] if idx < len(layer_stage) else 0
        sig = _cohort_layer_signature(
            lp, st, cand_producers=cand_producers, quant=model.quant, model_fields=model.metadata,
        )
        groups.setdefault(sig, []).append((st, lp))

    cohorts: list[LayerCohortSpec] = []
    cohort_by_layer: dict[int, int] = {}
    for c_idx, (sig, entries) in enumerate(groups.items()):
        stage = int(entries[0][0])
        rep_plan = entries[0][1]
        indices = tuple(int(lp.index) for _, lp in entries)
        cohorts.append(LayerCohortSpec(
            cohort_index=c_idx,
            stage=stage,
            representative_layer=indices[0],
            layer_indices=indices,
            representative_plan=rep_plan,
            signature=sig,
        ))
        for full_idx in indices:
            cohort_by_layer[full_idx] = c_idx

    draft_layers = 0
    if model.auxiliary.present:
        aux = model.auxiliary.value
        draft_layers = sum(
            max(0, draft.value.layers) for draft in (aux.mtp, aux.dspark) if draft.present
        )
    return LayerCohortPlan(
        cohorts=tuple(cohorts),
        cohort_by_layer=cohort_by_layer,
        stage_counts=stage_counts,
        total_target_layers=len(plans),
        total_draft_layers=draft_layers,
    )


def build_native_cohort_bindings(
    case: Case,
    *,
    include_final_tail: bool = True,
) -> tuple[CohortOccurrenceBinding, ...]:
    """Emit ordered ``0..L-1 (+ final)`` cohort bindings preserving exact depth geometry."""
    plan = discover_layer_cohorts(case)
    plans = case.model.layer_plans
    bindings: list[CohortOccurrenceBinding] = []
    for pos, lp in enumerate(plans):
        idx = int(lp.index)
        c_idx = plan.cohort_by_layer[idx]
        block = int(lp.residual_block_size or 0)
        depth_key = (
            ("attn_res_valid", (idx + block - 1) // block, idx % block == 0)
            if block > 0 else ("plain",)
        )
        bindings.append(CohortOccurrenceBinding(
            occurrence_index=pos,
            native_layer_id=idx,
            template_key=("cohort", c_idx),
            context_key=depth_key,
            is_final_tail=False,
        ))
    if include_final_tail:
        bindings.append(CohortOccurrenceBinding(
            occurrence_index=len(bindings),
            native_layer_id=len(plans),
            template_key=("final_tail",),
            context_key=("final", len(plans)),
            is_final_tail=True,
        ))
    return tuple(bindings)


def _is_target_body_op(op: OpSpec) -> bool:
    if op.layer < 0:
        return False
    oid = op.op_id
    if oid.startswith(_NON_BODY_OP_PREFIXES) or "recover_ssm" in oid:
        return False
    return op.family not in _NON_BODY_FAMILIES


def _is_diff_op_safe_to_price_isolated(op: OpSpec) -> bool:
    if float(op.link_bytes or 0.0) > 0.0:
        return False
    if op.stream.lower() not in _MAIN_COMPUTE_STREAMS:
        return False
    return not op.sharding.group_axis.present


def _body_layer_key(op: OpSpec) -> None | _LayerKey:
    if _is_target_body_op(op):
        return ("target", op.layer)
    if op.layer >= 0 and op.family not in _NON_BODY_FAMILIES:
        oid = op.op_id
        match = _SEQ_DRAFT_LAYER_RE.match(oid)
        if match is not None and "recover_ssm" not in oid:
            return (f"draft:{match.group(1)}", int(match[2]))
    return None


def _concurrent_aux_draft_scopes(
    r0_ops: Sequence[OpSpec],
    body_key_by_op: Mapping[str, tuple[str, int]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    draft_layers_by_scope: Mapping[str, Sequence[tuple[str, int]]],
) -> frozenset[str]:
    """Return draft scopes structurally concurrent with an off-stream non-body op."""
    if not draft_layers_by_scope:
        return frozenset()
    ops_by_id = {op.op_id: op for op in r0_ops}
    children: dict[str, list[str]] = {}
    for op in r0_ops:
        for dep in op.deps:
            if dep in ops_by_id:
                children.setdefault(dep, []).append(op.op_id)
    aux_non_body: list[tuple[str, str]] = []
    for op in r0_ops:
        if op.op_id in body_key_by_op:
            continue
        op_stream = (op.stream or "main")
        if op_stream == "main":
            continue
        has_work = bool(
            op.flops or op.vector_ops
            or op.hbm_bytes or op.mte2_bytes
            or op.mte3_bytes or op.link_bytes
            or op.matrix_flops_typed or op.matrix_flops
        )
        if has_work:
            aux_non_body.append((op.op_id, op_stream))
    if not aux_non_body:
        return frozenset()
    excluded: set[str] = set()
    for d_scope, d_keys in draft_layers_by_scope.items():
        if len(d_keys) < MIN_RUN_LENGTH:
            continue
        draft_streams = {
            (op.stream or "main")
            for dk in d_keys
            for op in by_layer.get(dk, ())
        }
        candidates = [oid for oid, st in aux_non_body if st not in draft_streams]
        if not candidates:
            continue
        anc: set[str] = set()
        stack = [op.op_id for op in by_layer.get(min(d_keys), ())]
        while stack:
            cur = stack.pop()
            if cur in anc:
                continue
            anc.add(cur)
            cur_op = ops_by_id.get(cur)
            if cur_op is not None:
                stack.extend(d for d in cur_op.deps if d in ops_by_id)
        desc: set[str] = set()
        stack = [op.op_id for op in by_layer.get(max(d_keys), ())]
        while stack:
            cur = stack.pop()
            if cur in desc:
                continue
            desc.add(cur)
            stack.extend(children.get(cur, ()))
        if any(oid not in anc and oid not in desc for oid in candidates):
            excluded.add(d_scope)
    return frozenset(excluded)


def _plan_native_cohort_reduction(
    eff_case: Case,
    r0_ops: Sequence[OpSpec],
    cohort_plan: LayerCohortPlan,
    *,
    reuse_preceding_warmup: bool = True,
    exclude_scopes: frozenset[str] = frozenset(),
) -> Slot[tuple[
    dict[str, tuple[str, int]],
    dict[tuple[str, int], list[OpSpec]],
    set[tuple[str, int]],
    dict[tuple[str, int], tuple[str, int]],
    dict[str, str],
    dict[tuple[str, int], dict[int, _DiffPair]],
    dict[_StagedPhysicalKey, OpSpec],
    frozenset[tuple[str, int]],
]]:
    """[Cohesive-Pipeline] Plan native layer-cohort reduction keys, warmup reuse, and body mappings in one pass."""
    from mindie_agent.sim.prediction.program.physical_key import physical_key

    pp = max(1, int(eff_case.runtime.parallel.pp or 1))
    microbatches = max(1, int(eff_case.runtime.pp_microbatches))
    if pp > 1 and microbatches > 1:
        return EMPTY_SLOT
    if len(eff_case.model.layer_plans or ()) < COHORT_MIN_BODY_LAYERS:
        return EMPTY_SLOT

    body_key_by_op: dict[str, tuple[str, int]] = {}
    by_layer: dict[tuple[str, int], list[OpSpec]] = {}
    stage_layers: dict[tuple[str, int], list[tuple[str, int]]] = {}
    draft_layers_by_scope: dict[str, list[tuple[str, int]]] = {}
    for op in r0_ops:
        bkey = _body_layer_key(op)
        if bkey is None:
            continue
        body_key_by_op[op.op_id] = bkey
        by_layer.setdefault(bkey, []).append(op)
        st_i = op.stage
        st_list = stage_layers.setdefault((bkey[0], st_i), [])
        if bkey not in st_list:
            st_list.append(bkey)
        if bkey[0] != "target":
            d_list = draft_layers_by_scope.setdefault(bkey[0], [])
            if bkey not in d_list:
                d_list.append(bkey)
    target_count = sum(1 for sc, _ in by_layer if sc == "target")
    if target_count < COHORT_MIN_BODY_LAYERS:
        return EMPTY_SLOT

    stage_first: dict[tuple[str, int], tuple[str, int]] = {
        sk: min(keys) for sk, keys in stage_layers.items() if keys
    }
    rep_layers: set[tuple[str, int]] = set()
    if pp > 1:
        for keys in stage_layers.values():
            if keys:
                rep_layers.add(min(keys))
                rep_layers.add(max(keys))
    skip_map: dict[tuple[str, int], tuple[str, int]] = {}
    op_rep_map: dict[str, str] = {}
    layer_diffs: dict[tuple[str, int], dict[int, _DiffPair]] = {}
    diff_ops_by_key: dict[_StagedPhysicalKey, OpSpec] = {}
    reused_warmup_reps: set[tuple[str, int]] = set()

    auto_exclude = _concurrent_aux_draft_scopes(r0_ops, body_key_by_op, by_layer, draft_layers_by_scope)
    eff_exclude = frozenset(exclude_scopes) | auto_exclude

    cohort_groups: list[tuple[tuple[str, int], tuple[tuple[str, int], ...]]] = []
    for c in cohort_plan.cohorts:
        t_skel: OrderedDict[tuple[int, tuple[tuple[str, str, str], ...]], list[_LayerKey]] = OrderedDict()
        for i in c.layer_indices:
            lk = ("target", int(i))
            ops_l = by_layer.get(lk, ())
            if not ops_l:
                continue
            stage_i = int(ops_l[0].stage or 0)
            skel = (stage_i, tuple((op.family, op.recipe, op.stream) for op in ops_l))
            t_skel.setdefault(skel, []).append(lk)
        for (stage_i, _), grp in t_skel.items():
            if "target" in eff_exclude:
                rep_layers.update(grp)
            elif (reuse_preceding_warmup and len(grp) >= MIN_RUN_LENGTH
                    and grp[0] != stage_first.get((grp[0][0], stage_i))):
                cohort_groups.append((grp[0], tuple(grp)))
                if len(grp) >= COHORT_MIN_STEADY_GROUP_LENGTH:
                    reused_warmup_reps.add(grp[0])
            elif len(grp) >= COHORT_MIN_STEADY_GROUP_LENGTH:
                rep_layers.add(grp[0])
                cohort_groups.append((grp[1], tuple(grp[1:])))
            else:
                rep_layers.update(grp)
    for _d_scope, d_keys in draft_layers_by_scope.items():
        if _d_scope not in eff_exclude and len(d_keys) >= MIN_RUN_LENGTH:
            by_skel: OrderedDict[tuple[int, tuple[tuple[str, str, str], ...]], list[_LayerKey]] = OrderedDict()
            for dk in sorted(d_keys):
                ops_d = by_layer.get(dk, ())
                if not ops_d:
                    continue
                stage_d = int(ops_d[0].stage or 0)
                skel = (stage_d, tuple((op.family, op.recipe, op.stream) for op in ops_d))
                by_skel.setdefault(skel, []).append(dk)
            for (stage_d, _), grp in by_skel.items():
                if (reuse_preceding_warmup and len(grp) >= MIN_RUN_LENGTH
                        and grp[0] != stage_first.get((grp[0][0], stage_d))):
                    cohort_groups.append((grp[0], tuple(grp)))
                    if len(grp) >= COHORT_MIN_STEADY_GROUP_LENGTH:
                        reused_warmup_reps.add(grp[0])
                elif len(grp) >= COHORT_MIN_STEADY_GROUP_LENGTH:
                    rep_layers.add(grp[0])
                    cohort_groups.append((grp[1], tuple(grp[1:])))
                else:
                    rep_layers.update(grp)
        else:
            rep_layers.update(d_keys)

    for rep_key, member_keys in cohort_groups:
        rep_ops = by_layer.get(rep_key, [])
        if not rep_ops:
            continue
        rep_layers.add(rep_key)
        rep_skel = tuple((op.family, op.recipe, op.stream) for op in rep_ops)
        rep_pkeys = tuple((op.stage, physical_key(op)) for op in rep_ops)
        for l_key in member_keys:
            if l_key == rep_key or l_key in rep_layers:
                continue
            l_ops = by_layer.get(l_key, [])
            l_skel = tuple((op.family, op.recipe, op.stream) for op in l_ops)
            if l_skel != rep_skel:
                rep_layers.add(l_key)
                continue
            safe = True
            cand_diffs: dict[int, _DiffPair] = {}
            for pos, (op_r, pkey_r, op_l) in enumerate(zip(rep_ops, rep_pkeys, l_ops, strict=True)):
                pkey_l = (int(op_l.stage), physical_key(op_l))
                if pkey_l != pkey_r:
                    if not _is_diff_op_safe_to_price_isolated(op_l) or not _is_diff_op_safe_to_price_isolated(op_r):
                        safe = False
                        break
                    cand_diffs[pos] = (pkey_r, pkey_l)
            if not safe:
                rep_layers.add(l_key)
                continue
            skip_map[l_key] = rep_key
            if cand_diffs:
                layer_diffs[l_key] = cand_diffs
                for pos, (pkey_r, pkey_l) in cand_diffs.items():
                    diff_ops_by_key.setdefault(pkey_r, rep_ops[pos])
                    diff_ops_by_key.setdefault(pkey_l, l_ops[pos])
            for op_r, op_l in zip(rep_ops, l_ops, strict=True):
                op_rep_map[op_l.op_id] = op_r.op_id
    if not skip_map:
        return EMPTY_SLOT
    active_reused = frozenset(reused_warmup_reps & set(skip_map.values()))
    return Slot.of((body_key_by_op, by_layer, rep_layers, skip_map, op_rep_map, layer_diffs, diff_ops_by_key, active_reused))


def _reduce_replica_graphs(
    graphs: Mapping[int, Sequence[OpSpec]],
    body_key_by_op: Mapping[str, tuple[str, int]],
    rep_layers: set[tuple[str, int]],
    external_keys: set[str],
) -> Slot[dict[int, tuple[OpSpec, ...]]]:
    reduced: dict[int, tuple[OpSpec, ...]] = {}
    for replica, r_ops in graphs.items():
        kept_set = {
            op.op_id for op in r_ops
            if (bkey := body_key_by_op.get(op.op_id)) is None or (bkey in rep_layers)
        }
        prev_by_stream: dict[str, str] = {}
        last_kept: Slot[str] = EMPTY_SLOT
        redirect: dict[str, str] = {}
        for op in r_ops:
            st = (op.stream or "main")
            if op.op_id in kept_set:
                prev_by_stream[st] = op.op_id
                last_kept = Slot.of(op.op_id)
            elif st in prev_by_stream:
                redirect[op.op_id] = prev_by_stream[st]
            elif last_kept.present:
                redirect[op.op_id] = last_kept.value
        red_ops: list[OpSpec] = []
        seen_so_far: set[str] = set()
        for op in r_ops:
            if op.op_id not in kept_set:
                continue
            new_deps: list[str] = []
            for dep in op.deps:
                if dep in kept_set or dep in external_keys:
                    new_deps.append(dep)
                else:
                    target = redirect.get(dep)
                    if target is None or target == op.op_id or target not in seen_so_far:
                        return EMPTY_SLOT
                    new_deps.append(target)
            dedup_deps = tuple({dep: None for dep in new_deps})
            red_ops.append(replace(op, deps=dedup_deps) if dedup_deps != op.deps else op)
            seen_so_far.add(op.op_id)
        reduced[int(replica)] = tuple(red_ops)
    return Slot.of(reduced)


def _has_cross_layer_overlap(
    tl_by_layer: Mapping[tuple[str, int], Sequence[_TimelineRow]],
    kept_layers_ordered: Sequence[tuple[str, int]],
) -> bool:
    prev_end_by_scope_stage: dict[tuple[str, int], float] = {}
    for l_key in kept_layers_ordered:
        rows = tl_by_layer.get(l_key, ())
        if not rows:
            continue
        stage = int(rows[0].get("stage", 0) or 0)
        l_start = min(float(r["ready_ms"]) for r in rows)
        l_end = max(float(r["complete_ms"]) for r in rows)
        ss = (l_key[0], stage)
        prev_end = prev_end_by_scope_stage.get(ss)
        if prev_end is not None and l_start + COHORT_CROSS_LAYER_OVERLAP_EPS_MS < prev_end:
            return True
        prev_end_by_scope_stage[ss] = l_end
    return False


class _DiffOpReport(TypedDict):
    duration_ms: float
    l2_touched: bool
    work: dict[str, float]
    recipes: dict[str, int]
    completed_tasks: int
    iso_rep_count: int
    serviced: NotRequired[dict[str, float]]
    busy_ms: NotRequired[dict[str, float]]
    exposed_breakdown_ms: NotRequired[dict[str, float]]
    exposed_available: NotRequired[bool]


def _report_float(value: _WireValue) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    raise ModelingError("layer_cohort_report_number_invalid")


def _report_int(value: _WireValue) -> int:
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError("layer_cohort_report_integer_invalid")


def _execution_count(ex: _ExecutionSummary, name: str) -> int:
    value = ex.get(name, 0)
    if isinstance(value, (int, float, str)):
        return int(value)
    raise ModelingError(f"layer_cohort_execution_count_invalid:{name}")


def _execution_numbers(
    ex: _ExecutionSummary, name: str, convert: Callable[[_WireValue], _T],
) -> dict[str, _T]:
    value = ex.get(name)
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {key: convert(item) for key, item in value.items()}
    raise ModelingError(f"layer_cohort_execution_counters_invalid:{name}")


def _price_depth_varying_ops(
    eff_case: Case,
    diff_ops_by_key: Mapping[_StagedPhysicalKey, OpSpec],
    *,
    evaluation: None | EvaluationContext,
    recipes: None | _ProgramSelection,
    replica: int = 0,
    replica_ids: Sequence[int] = (),
) -> tuple[dict[_StagedPhysicalKey, float], dict[_StagedPhysicalKey, _DiffOpReport]]:
    from mindie_agent.sim.prediction.graph_analysis import graph_costs

    if not diff_ops_by_key:
        return {}, {}
    reps = tuple(sorted(int(r) for r in (replica_ids or (replica,))))
    pkey_dur_ms: dict[_StagedPhysicalKey, float] = {}
    pkey_info: dict[_StagedPhysicalKey, _DiffOpReport] = {}
    for pkey, op in diff_ops_by_key.items():
        solo = replace(op, deps=())
        solo_graphs = {r: (solo,) for r in reps}
        rep = graph_costs(
            eff_case, solo_graphs, recipes=recipes, evaluation=evaluation,
            isolated=False, fast_span_only=True,
            layer_span_body_ids={solo.op_id: ("diff", 0)},
        )
        ex = rep.get("execution") or {}
        recipes_map = _execution_numbers(ex, "recipes", _report_int)
        fp_a, fp_b = rep.get("l2_residency_fingerprints") or ("", "")
        dur = float(rep["duration_ms"])
        pkey_dur_ms[pkey] = dur
        pkey_info[pkey] = {
            "duration_ms": dur,
            "l2_touched": bool(fp_a and fp_b and fp_a != fp_b),
            "work": {k: v for k, v in _execution_numbers(ex, "work", _report_float).items() if v},
            "recipes": recipes_map,
            "completed_tasks": _execution_count(ex, "completed_tasks"),
            "iso_rep_count": max(1, sum(recipes_map.values())),
        }
    return pkey_dur_ms, pkey_info


def _price_depth_varying_op_reports(
    eff_case: Case,
    diff_ops_by_key: Mapping[_StagedPhysicalKey, OpSpec],
    replica_ids: Sequence[int],
    *,
    evaluation: None | EvaluationContext,
    recipes: None | _ProgramSelection,
) -> dict[_StagedPhysicalKey, _DiffOpReport]:
    """Price each unique depth-varying articulation op via ``graph_costs`` across active replicas."""
    from mindie_agent.sim.prediction.graph_analysis import graph_costs

    if not diff_ops_by_key:
        return {}
    reps = tuple(sorted(int(r) for r in (replica_ids or (0,))))
    r0 = reps[0]
    reports: dict[_StagedPhysicalKey, _DiffOpReport] = {}
    for pkey, op in diff_ops_by_key.items():
        solo = replace(op, deps=())
        solo_graphs = {r: (solo,) for r in reps}
        rep = graph_costs(
            eff_case, solo_graphs, recipes=recipes, evaluation=evaluation,
            isolated=False, fast_span_only=False, timeline_replicas=(r0,),
            layer_span_body_ids={solo.op_id: ("diff", 0)},
        )
        ex = rep.get("execution") or {}
        recipes_map = _execution_numbers(ex, "recipes", _report_int)
        iso_rep_count = max(1, sum(recipes_map.values()))
        basis = rep.get("exposed_breakdown_basis") or {}
        fp_a, fp_b = rep.get("l2_residency_fingerprints") or ("", "")
        reports[pkey] = {
            "duration_ms": float(rep["duration_ms"]),
            "l2_touched": bool(fp_a and fp_b and fp_a != fp_b),
            "serviced": {k: v for k, v in _execution_numbers(ex, "serviced", _report_float).items() if v},
            "busy_ms": {k: v for k, v in _execution_numbers(ex, "resource_busy_ms", _report_float).items() if v},
            "work": {k: v for k, v in _execution_numbers(ex, "work", _report_float).items() if v},
            "recipes": recipes_map,
            "completed_tasks": _execution_count(ex, "completed_tasks"),
            "iso_rep_count": iso_rep_count,
            "exposed_breakdown_ms": {
                str(k): float(v) for k, v in (rep.get("exposed_breakdown_ms") or {}).items()
            },
            "exposed_available": bool(basis.get("available")),
        }
    return reports


def _build_cohort_probe_sinks(
    by_layer: Mapping[_LayerKey, Sequence[OpSpec]],
    probe_order: Sequence[tuple[_LayerKey, _LayerKey]],
) -> dict[Hashable, frozenset[str]]:
    """Return effective sink op IDs for each probed layer (avoids per-op C11 callback churn)."""
    sinks: dict[Hashable, frozenset[str]] = {}
    for pair in probe_order:
        for lk in pair:
            if lk in sinks:
                continue
            ops_l = by_layer.get(lk, ())
            if not ops_l:
                continue
            _, _, _, eff_sinks = _intra_layer_structure(ops_l)
            sinks[lk] = frozenset(ops_l[pos].op_id for pos in eff_sinks)
    return sinks


def _verify_full_cohort_diff_ops(
    red_report: _GraphResult,
    tl_by_layer: Mapping[tuple[str, int], Sequence[_TimelineRow]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    pid_reports: Mapping[_StagedPhysicalKey, _DiffOpReport],
) -> bool:
    """Verify every depth-varying op matches isolated timing on all replicas and has zero overlap."""
    eps = COHORT_CROSS_LAYER_OVERLAP_EPS_MS
    rep_tracked = red_report.get("replica_tracked_op_elapsed_ms")
    tracked_elapsed = red_report.get("tracked_op_elapsed_ms") or {}
    rep_ids = sorted((red_report.get("replica_layer_bounds") or {0: {}}).keys())
    primary_rep = rep_ids[0] if rep_ids else 0
    need_exposed = bool((red_report.get("exposed_breakdown_basis") or {}).get("available"))
    checked_rep_pos: set[tuple[tuple[str, int], int]] = set()
    for l_key, diffs in layer_diffs.items():
        rep_key = skip_map[l_key]
        rep_ops = by_layer[rep_key]
        rep_rows = tl_by_layer.get(rep_key, ())
        rows_by_id = {str(r["op_id"]): r for r in rep_rows}
        for pos, (pid_r, pid_l) in diffs.items():
            info_r = pid_reports.get(pid_r)
            info_l = pid_reports.get(pid_l)
            if info_r is None or info_l is None:
                return False
            if info_r.get("l2_touched") or info_l.get("l2_touched"):
                return False
            if need_exposed and (not info_r.get("exposed_available") or not info_l.get("exposed_available")):
                return False
            if (rep_key, pos) in checked_rep_pos:
                continue
            checked_rep_pos.add((rep_key, pos))
            oid = rep_ops[pos].op_id
            dur_r = float(info_r["duration_ms"])
            for r_i in rep_ids:
                obs_ms = (
                    rep_tracked.get((r_i, oid)) if rep_tracked is not None
                    else (tracked_elapsed.get(oid) if r_i == primary_rep else None)
                )
                if obs_ms is None or abs(float(obs_ms) - dur_r) > eps:
                    return False
            if rep_rows:
                row_r = rows_by_id.get(oid)
                if row_r is None or abs(float(row_r["elapsed_ms"]) - dur_r) > eps:
                    return False
                r_lo, r_hi = float(row_r["ready_ms"]), float(row_r["complete_ms"])
                for other in rep_rows:
                    if str(other["op_id"]) == oid:
                        continue
                    if float(other["ready_ms"]) + eps < r_hi and float(other["complete_ms"]) > r_lo + eps:
                        return False
    return True


def _emit_skipped_layer_rows(
    lyr: int,
    rep_rows: Sequence[_TimelineRow],
    rep_ops: Sequence[OpSpec],
    lyr_ops: Sequence[OpSpec],
    diffs: Mapping[int, _DiffPair],
    pid_dur_ms: Mapping[_StagedPhysicalKey, float],
    *,
    layer_start_ms: float,
) -> tuple[list[_TimelineRow], float]:
    rep_pos_by_id = {op.op_id: pos for pos, op in enumerate(rep_ops)}
    rep_base = min(float(r["ready_ms"]) for r in rep_rows)
    rep_span = max(float(r["complete_ms"]) for r in rep_rows) - rep_base
    emitted: list[_TimelineRow] = []
    intra_shift = 0.0
    for row in rep_rows:
        pos = rep_pos_by_id.get(str(row["op_id"]))
        if pos is None or pos >= len(lyr_ops):
            continue
        op_l = lyr_ops[pos]
        rep_i = int(row.get("replica", 0) or 0)
        rel_ready = float(row["ready_ms"]) - rep_base
        elapsed = float(row["elapsed_ms"])
        diff_pair = diffs.get(pos)
        if diff_pair is not None:
            pid_r, pid_l = diff_pair
            new_elapsed = float(pid_dur_ms[pid_l])
            delta = new_elapsed - float(pid_dur_ms[pid_r])
            eff_ready = layer_start_ms + rel_ready + intra_shift
            eff_end = eff_ready + new_elapsed
            intra_shift += delta
            elapsed = new_elapsed
        else:
            eff_ready = layer_start_ms + rel_ready + intra_shift
            eff_end = eff_ready + elapsed
        clone = row.copy()
        clone.update({
            "id": f"r{rep_i}:{op_l.op_id}",
            "op_id": op_l.op_id,
            "layer": lyr,
            "predecessors": [f"r{rep_i}:{d}" for d in op_l.deps],
            "ready_ms": eff_ready,
            "complete_ms": eff_end,
            "elapsed_ms": elapsed,
        })
        from mindie_agent.sim.prediction.native_binding import project_native_call
        native_call = project_native_call(op_l)
        if native_call is not None:
            clone["native_call"] = native_call.to_dict()
        else:
            clone.pop("native_call", None)
        emitted.append(clone)
    return emitted, rep_span + intra_shift


_REPLICA_PRED_RE = re.compile(r"^r(\d+):(.+)$")


def _expand_single_replica_timeline(
    rep_timeline: Sequence[_TimelineRow],
    body_key_by_op: Mapping[str, tuple[str, int]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    pid_dur_ms: Mapping[_StagedPhysicalKey, float],
    orig_ops_by_id: Mapping[str, OpSpec],
    peer_reps_out: dict[tuple[int, str], tuple[int, ...]],
) -> list[_TimelineRow]:
    tl_by_layer: dict[tuple[str, int], list[_TimelineRow]] = {}
    for row in rep_timeline:
        bkey = body_key_by_op.get(row["op_id"])
        if bkey is not None:
            tl_by_layer.setdefault(bkey, []).append(row)

    skipped_by_scope: dict[str, list[tuple[str, int]]] = {}
    for l_key in sorted(skip_map):
        skipped_by_scope.setdefault(l_key[0], []).append(l_key)
    cursors: dict[str, int] = {sc: 0 for sc in skipped_by_scope}
    expanded: list[_TimelineRow] = []
    shift_ms = 0.0
    last_end_by_scope: dict[str, float] = {}
    stream_tail: dict[tuple[int, int, str], str] = {}

    def _record_row(row_item: _TimelineRow) -> None:
        rep_i = int(row_item.get("replica", 0) or 0)
        st_i = int(row_item.get("stage", 0) or 0)
        stream_s = str(row_item.get("stream", "") or "main")
        skey = (rep_i, st_i, stream_s)
        op_id = row_item["op_id"]
        old_preds = row_item.get("predecessors") or ()
        peer_reps: list[int] = []
        non_rep_preds: list[str] = []
        for pred in old_preds:
            match = _REPLICA_PRED_RE.match(str(pred))
            if match is not None:
                p_rep = int(match.group(1))
                if p_rep != rep_i and p_rep not in peer_reps:
                    peer_reps.append(p_rep)
            else:
                non_rep_preds.append(str(pred))
        if peer_reps:
            peer_reps_out[(rep_i, op_id)] = tuple(peer_reps)
        orig_op = orig_ops_by_id.get(op_id)
        if orig_op is not None:
            preds = [f"r{rep_i}:{d}" for d in orig_op.deps]
            prev_s = stream_tail.get(skey)
            if prev_s is not None:
                preds.append(prev_s)
            preds.extend(non_rep_preds)
            row_item["predecessors"] = list({pred: None for pred in preds})
        stream_tail[skey] = str(row_item["id"])
        expanded.append(row_item)

    def _flush_scope(scope_name: str, upper_layer: Slot[int]) -> None:
        nonlocal shift_ms
        sk_list = skipped_by_scope.get(scope_name)
        if not sk_list:
            return
        cur = cursors[scope_name]
        while cur < len(sk_list):
            l_key = sk_list[cur]
            if upper_layer.present and l_key[1] >= upper_layer.value:
                break
            rep_key = skip_map[l_key]
            rep_rows = tl_by_layer.get(rep_key, ())
            if rep_rows:
                rows_l, span_l = _emit_skipped_layer_rows(
                    l_key[1], rep_rows, by_layer[rep_key], by_layer[l_key],
                    layer_diffs.get(l_key, {}), pid_dur_ms,
                    layer_start_ms=last_end_by_scope.get(scope_name, 0.0),
                )
                for row_l in rows_l:
                    _record_row(row_l)
                shift_ms += span_l
                last_end_by_scope[scope_name] = last_end_by_scope.get(scope_name, 0.0) + span_l
            cur += 1
        cursors[scope_name] = cur

    active_scope: Slot[str] = EMPTY_SLOT
    for row in rep_timeline:
        bkey = body_key_by_op.get(row["op_id"])
        if bkey is not None:
            if active_scope.present and active_scope.value != bkey[0]:
                _flush_scope(active_scope.value, EMPTY_SLOT)
            active_scope = Slot.of(bkey[0])
            _flush_scope(bkey[0], Slot.of(bkey[1]))
        elif active_scope.present:
            _flush_scope(active_scope.value, EMPTY_SLOT)
            active_scope = EMPTY_SLOT
        shifted = row.copy()
        r_ms = float(row["ready_ms"]) + shift_ms
        c_ms = float(row["complete_ms"]) + shift_ms
        shifted["ready_ms"] = r_ms
        shifted["complete_ms"] = c_ms
        _record_row(shifted)
        if bkey is not None and c_ms > last_end_by_scope.get(bkey[0], 0.0):
            last_end_by_scope[bkey[0]] = c_ms
    if active_scope.present:
        _flush_scope(active_scope.value, EMPTY_SLOT)
    return expanded


def _expand_cohort_timeline(
    red_timeline: Sequence[_TimelineRow],
    body_key_by_op: Mapping[str, tuple[str, int]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    pid_dur_ms: Mapping[_StagedPhysicalKey, float],
    orig_ops_by_id: Mapping[str, OpSpec],
    *,
    by_layer_by_rep: Mapping[int, Mapping[_LayerKey, Sequence[OpSpec]]],
    orig_ops_by_rep: Mapping[int, Mapping[str, OpSpec]],
) -> list[_TimelineRow]:
    by_rep: dict[int, list[_TimelineRow]] = {}
    for row in red_timeline:
        rep_i = int(row.get("replica", 0) or 0)
        by_rep.setdefault(rep_i, []).append(row)
    expanded: list[_TimelineRow] = []
    peer_reps_by_key: dict[tuple[int, str], tuple[int, ...]] = {}
    for rep_i, rep_rows in by_rep.items():
        rep_layers_map = by_layer_by_rep.get(rep_i, by_layer)
        rep_orig_map = orig_ops_by_rep.get(rep_i, orig_ops_by_id)
        expanded.extend(_expand_single_replica_timeline(
            rep_rows, body_key_by_op, rep_layers_map, skip_map,
            layer_diffs, pid_dur_ms, orig_ops_by_id=rep_orig_map,
            peer_reps_out=peer_reps_by_key,
        ))
    if peer_reps_by_key:
        local_preds: dict[tuple[int, str], list[str]] = {
            (int(row["replica"]), str(row["op_id"])): list(row.get("predecessors") or ())
            for row in expanded
        }
        for row in expanded:
            key = (int(row["replica"]), str(row["op_id"]))
            peers = peer_reps_by_key.get(key)
            if not peers:
                continue
            participants = sorted({key[0], *peers})
            merged: list[str] = []
            for p_rep in participants:
                p_preds = local_preds.get((p_rep, key[1]))
                if p_preds is not None:
                    merged.extend(p_preds)
                elif key[1] in orig_ops_by_rep.get(p_rep, {}):
                    p_op = orig_ops_by_rep[p_rep][key[1]]
                    merged.extend(f"r{p_rep}:{d}" for d in p_op.deps)
            row["predecessors"] = list({pred: None for pred in merged})
    return expanded


@dataclass(frozen=True, slots=True)
class _VerifiedLayer:
    scope: str
    layer: int


@dataclass(frozen=True, slots=True)
class CohortStructuralProof:
    """Formal soundness certificate authorizing native cohort layer skipping."""

    proven: bool
    reason: str
    verified_layers: tuple[_VerifiedLayer, ...] = ()
    l2_fingerprint_before: str = ""
    l2_fingerprint_after: str = ""


def _intra_layer_structure(
    layer_ops: Sequence[OpSpec],
) -> tuple[dict[str, int], tuple[tuple[int, ...], ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(pos_by_id, explicit_intra_deps, effective_entries, effective_sinks)``.

    Explicit ``op.deps`` are returned intact so any DAG mutation fails isomorphism.
    Effective entries and sinks additionally account for same-stream FIFO
    serialization (``runner.py:stream_tail``) for non-grouped ops on the same
    ``(stage, stream or "main")``.
    """
    pos_by_id = {op.op_id: pos for pos, op in enumerate(layer_ops)}
    intra_deps: list[tuple[int, ...]] = []
    eff_has_pred = [False] * len(layer_ops)
    eff_has_succ = [False] * len(layer_ops)
    last_on_stream: dict[tuple[int, str], int] = {}
    for pos, op in enumerate(layer_ops):
        deps = tuple(sorted({pos_by_id[d] for d in op.deps if d in pos_by_id}))
        intra_deps.append(deps)
        if deps:
            eff_has_pred[pos] = True
            for d_pos in deps:
                eff_has_succ[d_pos] = True
        if not op.execution.fusion.fusion_group_key.present:
            skey = (op.stage, (op.stream or "main"))
            prev_pos = last_on_stream.get(skey)
            if prev_pos is not None:
                eff_has_pred[pos] = True
                eff_has_succ[prev_pos] = True
            last_on_stream[skey] = pos
    entries = tuple(pos for pos, has_p in enumerate(eff_has_pred) if not has_p)
    sinks = tuple(pos for pos, has_s in enumerate(eff_has_succ) if not has_s)
    return pos_by_id, tuple(intra_deps), entries, sinks


def _is_serial_articulation_point(
    intra_deps: Sequence[tuple[int, ...]], target_pos: int,
) -> bool:
    """True iff every other op in the layer is a strict ancestor or descendant of ``target_pos``."""
    n = len(intra_deps)
    children: list[list[int]] = [[] for _ in range(n)]
    for pos, deps in enumerate(intra_deps):
        for d in deps:
            children[d].append(pos)
    ancestors: set[int] = set()
    stack = list(intra_deps[target_pos])
    while stack:
        cur = stack.pop()
        if cur not in ancestors:
            ancestors.add(cur)
            stack.extend(intra_deps[cur])
    descendants: set[int] = set()
    stack = list(children[target_pos])
    while stack:
        cur = stack.pop()
        if cur not in descendants:
            descendants.add(cur)
            stack.extend(children[cur])
    return (len(ancestors) + len(descendants) + 1) == n


def _layer_op_side_effects(op: OpSpec) -> tuple[str, str, str, int, float]:
    return (
        op.family,
        op.recipe,
        op.stream,
        op.stage,
        float(op.link_bytes or 0.0),
    )


def _check_layer_pair_equivalence(
    rep_ops: Sequence[OpSpec],
    l_ops: Sequence[OpSpec],
    diff_positions: Mapping[int, _DiffPair],
    physical_key_fn: Callable[[OpSpec], _PhysicalKey],
) -> tuple[bool, str, tuple[tuple[int, ...], ...], tuple[int, ...], tuple[int, ...]]:
    if not rep_ops or len(l_ops) != len(rep_ops):
        return False, "layer_op_count_mismatch", (), (), ()
    _, r_intra, r_entries, r_sinks = _intra_layer_structure(rep_ops)
    _, l_intra, l_entries, l_sinks = _intra_layer_structure(l_ops)
    if l_intra != r_intra or l_entries != r_entries or l_sinks != r_sinks:
        return False, "intra_layer_dag_mismatch", (), (), ()
    for pos, (op_r, op_l) in enumerate(zip(rep_ops, l_ops, strict=True)):
        if _layer_op_side_effects(op_l) != _layer_op_side_effects(op_r):
            return False, "layer_op_side_effect_mismatch", (), (), ()
        if pos in diff_positions:
            if not _is_serial_articulation_point(l_intra, pos):
                return False, "diff_op_not_serial_articulation", (), (), ()
            exp_pair = diff_positions[pos]
            if ((op_r.stage, physical_key_fn(op_r)), (op_l.stage, physical_key_fn(op_l))) != exp_pair:
                return False, "replica_diff_op_physical_key_mismatch", (), (), ()
        elif physical_key_fn(op_l) != physical_key_fn(op_r):
            return False, "replica_physical_key_mismatch", (), (), ()
    return True, "ok", l_intra, l_entries, l_sinks


def _build_scope_sync_chain(
    r_by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    struct_cache: Mapping[tuple[str, int], _LayerStructure],
) -> tuple[
    dict[str, list[tuple[str, int]]],
    dict[_LayerKey, _LayerKey],
    dict[_LayerKey, _LayerKey],
    dict[tuple[str, int], int],
    dict[tuple[str, int], int],
]:
    """Build per-scope layer ordering and prefix sums of unbroken same-stage synchronous cuts."""
    scope_layers: dict[str, list[tuple[str, int]]] = {}
    for bkey in sorted(r_by_layer):
        scope_layers.setdefault(bkey[0], []).append(bkey)
    prev_layer: dict[_LayerKey, _LayerKey] = {}
    next_layer: dict[_LayerKey, _LayerKey] = {}
    pos_in_scope: dict[tuple[str, int], int] = {}
    bad_cut_prefix: dict[tuple[str, int], int] = {}
    for ordered in scope_layers.values():
        bad_so_far = 0
        for idx, bkey in enumerate(ordered):
            pos_in_scope[bkey] = idx
            if idx + 1 < len(ordered):
                next_layer[bkey] = ordered[idx + 1]
            if idx > 0:
                prev_key = ordered[idx - 1]
                prev_layer[bkey] = prev_key
                prev_ops = r_by_layer[prev_key]
                cur_ops = r_by_layer[bkey]
                same_stage = int(prev_ops[0].stage or 0) == int(cur_ops[0].stage or 0)
                prev_sinks = {prev_ops[p].op_id for p in struct_cache[prev_key][3]}
                cur_entries = struct_cache[bkey][2]
                cut_ok = bool(
                    same_stage and prev_sinks and cur_entries
                    and all(prev_sinks.issubset(cur_ops[p].deps) for p in cur_entries)
                )
                if not cut_ok:
                    bad_so_far += 1
            bad_cut_prefix[bkey] = bad_so_far
    return scope_layers, prev_layer, next_layer, pos_in_scope, bad_cut_prefix


def _post_body_last_sink_ancestors(
    r_ops: Sequence[OpSpec],
    op_to_layer: Mapping[str, tuple[str, int]],
    all_last_sinks: set[str],
) -> dict[str, frozenset[str]]:
    """Compute transitive last-layer sink ancestors for non-body ops via non-body edges."""
    non_body = {op.op_id: op for op in r_ops if op.op_id not in op_to_layer}
    memo: dict[str, frozenset[str]] = {}
    visiting: set[str] = set()

    def _anc(oid: str) -> frozenset[str]:
        cached = memo.get(oid)
        if cached is not None:
            return cached
        if oid in visiting:
            return frozenset()
        visiting.add(oid)
        op = non_body.get(oid)
        found: set[str] = set()
        if op is not None:
            for dep in op.deps:
                if dep in all_last_sinks:
                    found.add(dep)
                elif dep in non_body:
                    found.update(_anc(dep))
        visiting.discard(oid)
        res = frozenset(found)
        memo[oid] = res
        return res

    for oid in non_body:
        _anc(oid)
    return memo


def _check_replica_boundary_cuts(
    r_ops: Sequence[OpSpec],
    body_key_by_op: Mapping[str, tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    external_inputs: None | Mapping[str, float],
    physical_key_fn: Callable[[OpSpec], _PhysicalKey],
) -> CohortStructuralProof:
    r_by_layer: dict[tuple[str, int], list[OpSpec]] = {}
    op_to_layer: dict[str, tuple[str, int]] = {}
    for op in r_ops:
        bkey = body_key_by_op.get(op.op_id)
        if bkey is not None:
            r_by_layer.setdefault(bkey, []).append(op)
            op_to_layer[op.op_id] = bkey
    struct_cache = {bkey: _intra_layer_structure(ops_list) for bkey, ops_list in r_by_layer.items()}
    scope_layers, prev_layer, next_layer, pos_in_scope, bad_prefix = _build_scope_sync_chain(
        r_by_layer, struct_cache,
    )
    last_sinks_by_scope = {
        scope: frozenset(r_by_layer[ordered[-1]][p].op_id for p in struct_cache[ordered[-1]][3])
        for scope, ordered in scope_layers.items()
    }
    post_ancestors = _post_body_last_sink_ancestors(
        r_ops, op_to_layer, set().union(*last_sinks_by_scope.values()) if last_sinks_by_scope else set(),
    )

    def _dominated_earlier(src_key: None | _LayerKey, dst_key: tuple[str, int]) -> bool:
        if src_key is None or src_key[0] != dst_key[0]:
            return False
        return (
            pos_in_scope.get(src_key, 0) < pos_in_scope.get(dst_key, 0)
            and bad_prefix.get(dst_key, -1) == bad_prefix.get(src_key, -2)
        )

    ext_map = {str(k): float(v) for k, v in (external_inputs or {}).items()}
    for op in r_ops:
        if any(ext_map.get(d, 0.0) > 0.0 for d in op.deps):
            return CohortStructuralProof(False, "nonzero_external_input_release")
    consumers_by_layer: dict[tuple[str, int], list[tuple[OpSpec, None | _LayerKey]]] = {}
    for op in r_ops:
        src_bkey = op_to_layer.get(op.op_id)
        for dep in op.deps:
            dep_bkey = op_to_layer.get(dep)
            if dep_bkey is not None and dep_bkey != src_bkey:
                consumers_by_layer.setdefault(dep_bkey, []).append((op, src_bkey))

    for l_key, rep_key in sorted(skip_map.items()):
        rep_ops = r_by_layer.get(rep_key, ())
        l_ops = r_by_layer.get(l_key, ())
        if not l_ops:
            return CohortStructuralProof(False, "layer_op_count_mismatch")
        ok, reason, _, l_entries, l_sinks = _check_layer_pair_equivalence(
            rep_ops, l_ops, layer_diffs.get(l_key, {}), physical_key_fn,
        )
        if not ok:
            return CohortStructuralProof(False, reason)
        prev_key = prev_layer.get(l_key)
        if prev_key is None or prev_key not in r_by_layer:
            return CohortStructuralProof(False, "skipped_layer_missing_predecessor")
        prev_ops = r_by_layer[prev_key]
        if int(prev_ops[0].stage or 0) != int(l_ops[0].stage or 0):
            return CohortStructuralProof(False, "skipped_layer_crosses_stage")
        prev_sink_ids = {prev_ops[p].op_id for p in struct_cache[prev_key][3]}
        l_pos = struct_cache[l_key][0]
        for op in l_ops:
            ext_deps = [d for d in op.deps if d not in l_pos]
            if any(
                op_to_layer.get(d) != prev_key and not _dominated_earlier(op_to_layer.get(d), l_key)
                for d in ext_deps
            ):
                return CohortStructuralProof(False, "non_adjacent_cross_layer_dependency")
        if not prev_sink_ids or any(not prev_sink_ids.issubset(l_ops[p].deps) for p in l_entries):
            return CohortStructuralProof(False, "layer_boundary_not_synchronous_cut")
        l_sink_ids = {l_ops[p].op_id for p in l_sinks}
        nxt_key = next_layer.get(l_key)
        last_key = scope_layers[l_key[0]][-1]
        last_sink_ids = last_sinks_by_scope[l_key[0]]
        for cons_op, cons_bkey in consumers_by_layer.get(l_key, ()):
            if nxt_key is not None and cons_bkey != nxt_key:
                dom_body = cons_bkey is not None and _dominated_earlier(l_key, cons_bkey)
                dom_post = (
                    cons_bkey is None
                    and (l_key == last_key or _dominated_earlier(l_key, last_key))
                    and bool(last_sink_ids)
                    and last_sink_ids.issubset(post_ancestors.get(cons_op.op_id, ()))
                )
                if not (dom_body or dom_post):
                    return CohortStructuralProof(False, "skipped_layer_skip_edge_consumer")
            if nxt_key is None and cons_bkey is not None:
                return CohortStructuralProof(False, "skipped_layer_cross_scope_consumer")
        if nxt_key is not None and nxt_key in r_by_layer:
            nxt_ops = r_by_layer[nxt_key]
            nxt_entries = struct_cache[nxt_key][2]
            if not l_sink_ids or any(not l_sink_ids.issubset(nxt_ops[p].deps) for p in nxt_entries):
                return CohortStructuralProof(False, "next_layer_not_synchronous_cut")

    for rep_key in sorted(set(skip_map.values())):
        rep_ops = r_by_layer.get(rep_key, ())
        rep_pos, _, rep_entries, _ = struct_cache[rep_key]
        prev_rep = prev_layer.get(rep_key)
        if prev_rep is not None and prev_rep in r_by_layer:
            prev_ops = r_by_layer[prev_rep]
            prev_sink_ids = {prev_ops[p].op_id for p in struct_cache[prev_rep][3]}
            for op in rep_ops:
                ext_deps = [d for d in op.deps if d not in rep_pos]
                if any(
                    op_to_layer.get(d) != prev_rep and not _dominated_earlier(op_to_layer.get(d), rep_key)
                    for d in ext_deps
                ):
                    return CohortStructuralProof(False, "rep_layer_non_adjacent_dependency")
            if not prev_sink_ids or any(not prev_sink_ids.issubset(rep_ops[p].deps) for p in rep_entries):
                return CohortStructuralProof(False, "rep_layer_not_synchronous_cut")
        else:
            entry_ext_times = [ext_map[d] for pos in rep_entries for d in rep_ops[pos].deps if d in ext_map]
            max_entry_t = max(entry_ext_times, default=0.0)
            for pos, op in enumerate(rep_ops):
                if pos not in rep_entries and any(d in ext_map and ext_map[d] > max_entry_t for d in op.deps):
                    return CohortStructuralProof(False, "rep_layer_late_external_trigger")

    branch_proof = _check_non_body_branch_safety(
        r_ops, op_to_layer, r_by_layer, struct_cache, skip_map,
        last_sinks_by_scope, post_ancestors,
    )
    if branch_proof.present:
        return branch_proof.value

    return CohortStructuralProof(
        True, "structural_verified",
        tuple(_VerifiedLayer(scope, layer) for scope, layer in sorted(skip_map)),
    )


def _check_non_body_branch_safety(
    r_ops: Sequence[OpSpec],
    op_to_layer: Mapping[str, tuple[str, int]],
    r_by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    struct_cache: Mapping[_LayerKey, _LayerStructure],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    last_sinks_by_scope: Mapping[str, frozenset[str]],
    post_ancestors: Mapping[str, frozenset[str]],
) -> Slot[CohortStructuralProof]:
    """Reject non-body ops that fork before skipped layers or cut inside a skipped terminal layer."""
    max_skipped_by_scope: dict[str, tuple[str, int]] = {}
    for s_lk in skip_map:
        cur_max = max_skipped_by_scope.get(s_lk[0])
        if cur_max is None or s_lk > cur_max:
            max_skipped_by_scope[s_lk[0]] = s_lk
    for op in r_ops:
        if op.op_id in op_to_layer:
            continue
        deps_by_scope: dict[str, list[tuple[str, int]]] = {}
        for dep in op.deps:
            dep_lk = op_to_layer.get(dep)
            if dep_lk is not None:
                deps_by_scope.setdefault(dep_lk[0], []).append(dep_lk)
        if not deps_by_scope:
            continue
        op_anc = post_ancestors.get(op.op_id, frozenset())
        for sc, lks in deps_by_scope.items():
            max_skip = max_skipped_by_scope.get(sc)
            if max_skip is None:
                continue
            latest_lk = max(lks)
            last_sinks = last_sinks_by_scope.get(sc, frozenset())
            if latest_lk < max_skip:
                if not (last_sinks and last_sinks.issubset(op_anc)):
                    return Slot.of(CohortStructuralProof(False, "non_body_forks_before_skipped_layer"))
            elif latest_lk in skip_map:
                latest_ops = r_by_layer.get(latest_lk, ())
                latest_sinks = frozenset(latest_ops[p].op_id for p in struct_cache[latest_lk][3])
                if not latest_sinks or not latest_sinks.issubset(set(op.deps) | set(op_anc)):
                    return Slot.of(CohortStructuralProof(False, "non_body_not_synchronous_cut"))
    return EMPTY_SLOT


def _prove_structural_equivalence(
    graphs: Mapping[int, Sequence[OpSpec]],
    body_key_by_op: Mapping[str, tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    *,
    include_submission: bool,
    external_inputs: None | Mapping[str, float],
) -> CohortStructuralProof:
    if include_submission:
        return CohortStructuralProof(False, "host_submission_pipelining_active")
    from mindie_agent.sim.prediction.program.physical_key import physical_key

    for r_ops in graphs.values():
        proof = _check_replica_boundary_cuts(
            r_ops, body_key_by_op, skip_map, layer_diffs, external_inputs, physical_key,
        )
        if not proof.proven:
            return proof
    return CohortStructuralProof(
        True, "structural_verified",
        tuple(_VerifiedLayer(scope, layer) for scope, layer in sorted(skip_map)),
    )


def _has_non_body_overlap(
    non_body_intervals: Sequence[tuple[float, float]],
    rep_intervals: Sequence[tuple[float, float]],
) -> bool:
    eps = COHORT_CROSS_LAYER_OVERLAP_EPS_MS
    for nb_lo, nb_hi in non_body_intervals:
        for rep_lo, rep_hi in rep_intervals:
            if nb_lo + eps < rep_hi and nb_hi > rep_lo + eps:
                return True
    return False


def _build_cohort_probe_order(
    rep_layers: set[tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
) -> Slot[tuple[tuple[_LayerKey, _LayerKey], ...]]:
    """Pair each steady representative layer with its immediately preceding kept layer."""
    previous_by_layer: dict[_LayerKey, _LayerKey] = {}
    previous = None
    for layer in sorted(rep_layers):
        if previous is not None and previous[0] == layer[0]:
            previous_by_layer[layer] = previous
        previous = layer
    order: list[tuple[tuple[str, int], tuple[str, int]]] = []
    for rep_key in sorted(set(skip_map.values())):
        predecessor = previous_by_layer.get(rep_key)
        if predecessor is None:
            return EMPTY_SLOT
        order.append((rep_key, predecessor))
    return Slot.of(tuple(order))


def _layer_has_cross_dp_collective(ops: Sequence[OpSpec]) -> bool:
    for op in ops:
        group_axis = op.sharding.group_axis
        axis = group_axis.value.value if group_axis.present else ""
        if axis in _CROSS_DP_GROUP_AXES:
            return True
    return False


def _graph_has_cross_dp_collective(
    eff_case: Case,
    graphs: Mapping[int, Sequence[OpSpec]],
) -> bool:
    """True when active replicas share any cross-replica collective join anywhere in the graph."""
    if len(graphs) <= 1:
        return False
    from mindie_agent.sim.prediction.sharding.local_tp import collective_requires_cohort
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(eff_case.machine, eff_case.runtime.parallel)
    for r_ops in graphs.values():
        for op in r_ops:
            group_axis = op.sharding.group_axis
            axis = group_axis.value.value if group_axis.present else ""
            if axis in _CROSS_DP_GROUP_AXES or collective_requires_cohort(op, topology):
                return True
    return False


def _verify_cohort_steady_deltas(
    red_report: _GraphResult,
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    *,
    require_aligned: bool,
    has_cross_dp_collective: bool = False,
) -> Slot[Mapping[Hashable, _LayerDelta]]:
    """Verify per-representative L2/STARS invariance (and alignment when needed)."""
    rep_targets = sorted(set(skip_map.values()))
    deltas = red_report.get("cohort_layer_deltas")
    if deltas:
        for rk in rep_targets:
            d_info = deltas.get(rk)
            if not d_info or not d_info.get("l2_steady") or not d_info.get("stars_steady", True):
                return EMPTY_SLOT
            if require_aligned and not d_info.get("aligned"):
                return EMPTY_SLOT
            if not d_info.get("aligned") and (
                has_cross_dp_collective or _layer_has_cross_dp_collective(by_layer.get(rk, ()))
            ):
                return EMPTY_SLOT
        return Slot.of(deltas)
    fp_before, fp_after = red_report.get("l2_residency_fingerprints") or ("", "")
    if not fp_before or fp_before != fp_after:
        return EMPTY_SLOT
    if require_aligned and red_report.get("resources"):
        return EMPTY_SLOT
    return Slot.of({})


def _verify_replica_bounds_and_expand(
    red_report: _GraphResult,
    rep_layers: set[tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    probe_order: Sequence[tuple[tuple[str, int], tuple[str, int]]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    pid_dur_ms: Mapping[_StagedPhysicalKey, float],
    *,
    has_cross_dp_collective: bool = False,
) -> Slot[tuple[float, float, dict[int, float], dict[int, dict[_LayerKey, float]]]]:
    """Validate non-overlap across scopes/streams per replica and return expanded ends."""
    rep_bounds_by_rep = red_report.get("replica_layer_bounds")
    if not rep_bounds_by_rep:
        single = red_report.get("layer_bounds")
        if not single:
            return EMPTY_SLOT
        rep_bounds_by_rep = {0: single}
    non_body_by_rep = red_report.get("replica_non_body_bounds")
    if non_body_by_rep is None:
        non_body_by_rep = {0: red_report.get("non_body_bounds") or []}
    input_ready_ms = float(red_report.get("input_ready_ms", 0.0) or 0.0)
    default_complete = float(red_report.get("complete_ms", input_ready_ms + float(red_report["duration_ms"])))
    rep_complete_by_rep = red_report.get("replica_complete_ms") or {
        r: default_complete for r in rep_bounds_by_rep
    }
    eps = COHORT_CROSS_LAYER_OVERLAP_EPS_MS
    rep_targets = set(skip_map.values())
    probe_prev = dict(probe_order)
    expanded_ends: dict[int, float] = {}
    added_by_rep: dict[int, float] = {}
    skipped_dur_by_rep: dict[int, dict[tuple[str, int], float]] = {}
    for rep_i, bounds in rep_bounds_by_rep.items():
        prev_by_scope_stage: dict[tuple[str, int], float] = {}
        rep_intervals_by_scope: dict[str, list[tuple[float, float]]] = {}
        scope_intervals: dict[str, list[tuple[float, float]]] = {}
        for l_key in sorted(rep_layers):
            entry = bounds.get(l_key)
            if entry is None:
                return EMPTY_SLOT
            st_i, lo_ms, hi_ms = entry
            ss = (l_key[0], st_i)
            prev_end = prev_by_scope_stage.get(ss)
            if prev_end is not None and lo_ms + eps < prev_end:
                return EMPTY_SLOT
            prev_by_scope_stage[ss] = hi_ms
            scope_intervals.setdefault(l_key[0], []).append((float(lo_ms), float(hi_ms)))
            if l_key in rep_targets:
                prev_k = probe_prev.get(l_key)
                if prev_k is not None:
                    prev_entry = bounds.get(prev_k)
                    if prev_entry is None or abs(float(lo_ms) - float(prev_entry[2])) > eps:
                        return EMPTY_SLOT
                rep_intervals_by_scope.setdefault(l_key[0], []).append((float(lo_ms), float(hi_ms)))
        non_body_ivs = list(non_body_by_rep.get(rep_i, ()))
        for sc, rep_ivs in rep_intervals_by_scope.items():
            other_ivs = list(non_body_ivs)
            for other_sc, ivs in scope_intervals.items():
                if other_sc != sc:
                    other_ivs.extend(ivs)
            if _has_non_body_overlap(other_ivs, rep_ivs):
                return EMPTY_SLOT
        base_end = float(rep_complete_by_rep.get(rep_i, default_complete))
        rep_added = 0.0
        rep_skip_durs: dict[tuple[str, int], float] = {}
        for l_key, rep_key in skip_map.items():
            entry = bounds.get(rep_key)
            if entry is None:
                return EMPTY_SLOT
            delta = sum(
                float(pid_dur_ms[pid_l]) - float(pid_dur_ms[pid_r])
                for pid_r, pid_l in layer_diffs.get(l_key, {}).values()
            )
            layer_ms = (float(entry[2]) - float(entry[1])) + delta
            rep_skip_durs[l_key] = layer_ms
            rep_added += layer_ms
        expanded_ends[int(rep_i)] = base_end + rep_added
        added_by_rep[int(rep_i)] = rep_added
        skipped_dur_by_rep[int(rep_i)] = rep_skip_durs
    if not expanded_ends:
        return EMPTY_SLOT
    if (has_cross_dp_collective and len(added_by_rep) > 1
            and max(added_by_rep.values()) - min(added_by_rep.values()) > eps):
        return EMPTY_SLOT
    end_ms = max(expanded_ends.values())
    return Slot.of((end_ms - input_ready_ms, end_ms, expanded_ends, skipped_dur_by_rep))


def _strip_internal_cohort_fields(out: _GraphResult) -> None:
    out.pop("layer_bounds", None)
    out.pop("replica_layer_bounds", None)
    out.pop("non_body_bounds", None)
    out.pop("replica_non_body_bounds", None)
    out.pop("replica_complete_ms", None)
    out.pop("tracked_op_elapsed_ms", None)
    out.pop("replica_tracked_op_elapsed_ms", None)
    out.pop("cohort_layer_deltas", None)
    out.pop("_dedup_recorded_replicas", None)
    out.pop("_replica_step_windows", None)


def _shifted_replica_windows(
    graphs: Mapping[int, Sequence[OpSpec]],
    body_key_by_op: Mapping[str, tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    skipped_dur_by_rep: Mapping[int, Mapping[tuple[str, int], float]],
    added_ms_by_rep: Mapping[int, float],
    raw_windows: Mapping[int, _StepWindow],
    recorded_reps: Sequence[int],
) -> dict[int, tuple[list[float], list[float]]]:
    """Shift reduced commit and delivery timestamps by transitive ancestor skipped layers."""
    out: dict[int, tuple[list[float], list[float]]] = {}
    if not raw_windows:
        return out
    skip_set = set(skip_map)
    for rep_i in recorded_reps:
        win = raw_windows.get(rep_i)
        if not win:
            continue
        commits_raw = win.get("commits") or {}
        deliveries_raw = win.get("deliveries") or {}
        rep_ops = graphs.get(rep_i, ())
        ops_by_id = {op.op_id: op for op in rep_ops}
        req_commit_ops: dict[str, list[OpSpec]] = {}
        for op in rep_ops:
            if op.family == "token_commit":
                for req in (op.requests or ()):
                    req_commit_ops.setdefault(str(req), []).append(op)
        rep_skip_durs = skipped_dur_by_rep.get(rep_i) or {}
        req_shift: dict[str, float] = {}
        shifted_commits: list[float] = []
        for req, ts in commits_raw.items():
            c_ops = req_commit_ops.get(str(req), ())
            if c_ops and rep_skip_durs:
                visited: set[str] = set()
                stack = [d for op in c_ops for d in op.deps]
                anc_skipped: set[tuple[str, int]] = set()
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    lk = body_key_by_op.get(cur)
                    if lk is not None and lk in skip_set:
                        anc_skipped.add(lk)
                    cur_op = ops_by_id.get(cur)
                    if cur_op is not None:
                        stack.extend(cur_op.deps)
                shift = sum(float(rep_skip_durs.get(lk, 0.0)) for lk in anc_skipped)
            elif c_ops:
                shift = 0.0
            else:
                shift = float(added_ms_by_rep.get(rep_i, 0.0))
            req_shift[str(req)] = shift
            shifted_commits.append(float(ts) + shift)
        shifted_deliveries = [
            float(ts) + float(req_shift.get(str(req), added_ms_by_rep.get(rep_i, 0.0)))
            for req, ts in deliveries_raw.items()
        ]
        out[rep_i] = (shifted_commits, shifted_deliveries)
    return out


def _update_step_totals_block(
    block: Mapping[str, _WireValue],
    *,
    added_ops: int,
    added_ms: float,
    step_durations: Sequence[float],
    commit_times: Sequence[float],
    delivery_times: Sequence[float],
) -> dict[str, _WireValue]:
    updated: dict[str, _WireValue] = dict(block)
    updated["operators"] = _report_int(updated.get("operators", 0)) + int(added_ops)
    updated["device_duration_sum_ms"] = _report_float(updated["device_duration_sum_ms"]) + float(added_ms)
    dur = updated.get("duration_ms")
    if isinstance(dur, Mapping):
        new_dur = dict(dur)
        steps = _report_int(updated.get("steps", 0) or 0)
        if step_durations and steps == len(step_durations):
            total_sum = sum(float(v) for v in step_durations)
            new_dur["sum"] = total_sum
            new_dur["mean"] = total_sum / steps if steps else None
            new_dur["min"] = min(float(v) for v in step_durations)
            new_dur["max"] = max(float(v) for v in step_durations)
        else:
            new_sum = _report_float(new_dur.get("sum", 0.0) or 0.0) + float(added_ms)
            new_dur["sum"] = new_sum
            new_dur["mean"] = new_sum / steps if steps else None
            if new_dur.get("min") is not None and steps == 1:
                new_dur["min"] = new_sum
            if new_dur.get("max") is not None and steps == 1:
                new_dur["max"] = new_sum
        updated["duration_ms"] = new_dur
    win = updated.get("request_event_windows_ms")
    if isinstance(win, Mapping) and (commit_times or delivery_times):
        new_win = dict(win)
        if commit_times:
            new_win["first_commit"] = min(float(v) for v in commit_times)
            new_win["last_commit"] = max(float(v) for v in commit_times)
        if delivery_times:
            new_win["first_delivery"] = min(float(v) for v in delivery_times)
            new_win["last_delivery"] = max(float(v) for v in delivery_times)
        updated["request_event_windows_ms"] = new_win
    return updated


def _reconstruct_cohort_step_summary(
    ex: _ExecutionSummary,
    red_report: _GraphResult,
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    expanded_ends_by_rep: Mapping[int, float],
    *,
    by_layer_by_rep: Mapping[int, Mapping[_LayerKey, Sequence[OpSpec]]],
    graphs: Mapping[int, Sequence[OpSpec]],
    body_key_by_op: Mapping[str, _LayerKey],
    skipped_dur_by_rep: Mapping[int, Mapping[_LayerKey, float]],
) -> None:
    """Reconstruct ``execution.step_summary`` from full-depth skipped ops and replica durations."""
    ss = ex.get("step_summary")
    if not isinstance(ss, Mapping):
        return
    all_rep_ids = sorted(int(r) for r in (red_report.get("replicas") or expanded_ends_by_rep.keys() or (0,)))
    recorded_raw = red_report.get("_dedup_recorded_replicas")
    rep_ids = sorted(int(r) for r in recorded_raw) if recorded_raw else all_rep_ids
    input_ready_ms = float(red_report.get("input_ready_ms", 0.0) or 0.0)
    default_red_end = float(red_report.get("complete_ms", input_ready_ms + red_report["duration_ms"]))
    red_complete_by_rep = red_report.get("replica_complete_ms") or {}
    skipped_ops_by_rep: dict[int, int] = {}
    added_ms_by_rep: dict[int, float] = {}
    dur_by_rep: dict[int, float] = {}
    skipped_op_list: list[OpSpec] = []
    for rep_i in rep_ids:
        rep_layers_map = by_layer_by_rep.get(rep_i, by_layer)
        rep_skipped = [op for l_key in skip_map for op in rep_layers_map.get(l_key, ())]
        skipped_ops_by_rep[rep_i] = len(rep_skipped)
        skipped_op_list.extend(rep_skipped)
        red_end = float(red_complete_by_rep.get(rep_i, default_red_end))
        exp_end = float(expanded_ends_by_rep.get(rep_i, red_end))
        added_ms_by_rep[rep_i] = exp_end - red_end
        dur_by_rep[rep_i] = exp_end - input_ready_ms

    shifted_wins = _shifted_replica_windows(
        graphs, body_key_by_op, skip_map, skipped_dur_by_rep,
        added_ms_by_rep, red_report.get("_replica_step_windows") or {}, rep_ids,
    )
    all_commits = [t for r in rep_ids for t in shifted_wins.get(r, ([], []))[0]]
    all_deliveries = [t for r in rep_ids for t in shifted_wins.get(r, ([], []))[1]]
    new_ss: dict[str, _WireValue] = dict(ss)
    totals = new_ss.get("total")
    if isinstance(totals, Mapping):
        new_ss["total"] = _update_step_totals_block(
            totals,
            added_ops=sum(skipped_ops_by_rep.values()),
            added_ms=sum(added_ms_by_rep.values()),
            step_durations=[dur_by_rep[r] for r in rep_ids],
            commit_times=all_commits,
            delivery_times=all_deliveries,
        )
    groups_raw = new_ss.get("groups")
    if isinstance(groups_raw, list) and groups_raw:
        scope_by_rep = red_report.get("replay_scope_by_replica") or {}
        new_groups = []
        for grp in groups_raw:
            if not isinstance(grp, Mapping):
                new_groups.append(grp)
                continue
            if len(groups_raw) == 1:
                g_reps = rep_ids
            else:
                g_scope = grp.get("replay_scope")
                g_reps = [r for r in rep_ids if scope_by_rep.get(r) == g_scope] or rep_ids
            g_commits = [t for r in g_reps for t in shifted_wins.get(r, ([], []))[0]]
            g_deliveries = [t for r in g_reps for t in shifted_wins.get(r, ([], []))[1]]
            new_groups.append(_update_step_totals_block(
                grp,
                added_ops=sum(skipped_ops_by_rep.get(r, 0) for r in g_reps),
                added_ms=sum(added_ms_by_rep.get(r, 0.0) for r in g_reps),
                step_durations=[dur_by_rep[r] for r in g_reps],
                commit_times=g_commits,
                delivery_times=g_deliveries,
            ))
        new_ss["groups"] = new_groups
    sels_raw = new_ss.get("implementation_selections")
    if isinstance(sels_raw, list) and skipped_op_list:
        from mindie_agent.sim.prediction.implementation_selection import graph_selections
        selection_fields = ("selector", "case", "implementation", "coverage", "model_scope")
        extra_calls: dict[tuple[str | int, ...], int] = {}
        for dec in graph_selections(skipped_op_list):
            values = tuple(dec[field] for field in selection_fields)
            key = tuple(value for value in values if isinstance(value, (str, int)))
            if len(key) != len(selection_fields):
                raise ModelingError("layer_cohort_selection_key_invalid")
            extra_calls[key] = extra_calls.get(key, 0) + 1
        if extra_calls:
            new_sels: list[_WireValue] = []
            for item in sels_raw:
                if isinstance(item, Mapping):
                    values = tuple(item.get(field) for field in selection_fields)
                    key = tuple(value for value in values if isinstance(value, (str, int)))
                    if inc := extra_calls.get(key, 0):
                        updated_item: dict[str, _WireValue] = dict(item)
                        updated_item["calls"] = _report_int(item.get("calls", 0)) + inc
                        item = updated_item
                new_sels.append(item)
            new_ss["implementation_selections"] = new_sels
    ex["step_summary"] = new_ss


def _scale_fast_cohort_execution_counters(
    ex: _ExecutionSummary,
    deltas: Mapping[Hashable, _LayerDelta],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    diff_info: Mapping[_StagedPhysicalKey, _DiffOpReport],
) -> None:
    """Conserve ``execution.work`` and ``execution.recipes`` across skipped layers in fast mode."""
    if not deltas:
        return
    skip_counts: dict[tuple[str, int], int] = {}
    for rep_key in skip_map.values():
        skip_counts[rep_key] = skip_counts.get(rep_key, 0) + 1
    add_work: dict[str, float] = {}
    add_recipes: dict[str, int] = {}
    add_tasks = 0
    for rk, cnt in skip_counts.items():
        d_info = deltas.get(rk)
        if not d_info:
            continue
        for k, v in (d_info.get("work") or {}).items():
            add_work[k] = add_work.get(k, 0.0) + cnt * float(v)
        for k, v in (d_info.get("recipes") or {}).items():
            add_recipes[k] = add_recipes.get(k, 0) + cnt * int(v)
        add_tasks += cnt * int(d_info.get("completed_tasks", 0) or 0)
    for l_key, diffs in layer_diffs.items():
        d_info = deltas.get(skip_map[l_key])
        active_reps = max(1, d_info["active_rep_count"]) if d_info else 1
        for pid_r, pid_l in diffs.values():
            ir = diff_info.get(pid_r)
            il = diff_info.get(pid_l)
            if ir is None or il is None:
                continue
            r_scale = float(active_reps) / float(max(1, int(ir.get("iso_rep_count", 1) or 1)))
            l_scale = float(active_reps) / float(max(1, int(il.get("iso_rep_count", 1) or 1)))
            for k in set(ir["work"]) | set(il["work"]):
                add_work[k] = add_work.get(k, 0.0) + l_scale * float(il["work"].get(k, 0.0)) - r_scale * float(ir["work"].get(k, 0.0))
            for k in set(ir["recipes"]) | set(il["recipes"]):
                add_recipes[k] = add_recipes.get(k, 0) + int(round(
                    l_scale * int(il["recipes"].get(k, 0)) - r_scale * int(ir["recipes"].get(k, 0))
                ))
            add_tasks += int(round(
                l_scale * int(il.get("completed_tasks", 0)) - r_scale * int(ir.get("completed_tasks", 0))
            ))
    if isinstance(ex.get("work"), Mapping) and add_work:
        wk = _execution_numbers(ex, "work", _report_float)
        for k, dv in add_work.items():
            wk[k] = float(wk.get(k, 0.0)) + dv
        ex["work"] = wk
    if isinstance(ex.get("recipes"), Mapping) and add_recipes:
        rc = _execution_numbers(ex, "recipes", _report_int)
        for k, dv in add_recipes.items():
            rc[k] = int(rc.get(k, 0)) + dv
        ex["recipes"] = rc
    if "completed_tasks" in ex and add_tasks:
        ex["completed_tasks"] = _execution_count(ex, "completed_tasks") + add_tasks


def _assemble_fast_cohort_report(
    eff_case: Case,
    red_report: _GraphResult,
    body_key_by_op: Mapping[str, tuple[str, int]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    rep_layers: set[tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    probe_order: Sequence[tuple[tuple[str, int], tuple[str, int]]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    diff_ops_by_key: Mapping[_StagedPhysicalKey, OpSpec],
    graphs: Mapping[int, Sequence[OpSpec]],
    *,
    evaluation: None | EvaluationContext,
    recipes: None | _ProgramSelection,
    primary_rep: int = 0,
    by_layer_by_rep: Mapping[int, Mapping[_LayerKey, Sequence[OpSpec]]],
) -> Slot[_GraphResult]:
    has_cross_dp = _graph_has_cross_dp_collective(eff_case, graphs)
    steady_deltas = _verify_cohort_steady_deltas(
        red_report, by_layer, skip_map, require_aligned=False,
        has_cross_dp_collective=has_cross_dp,
    )
    if not steady_deltas.present:
        return EMPTY_SLOT
    deltas = steady_deltas.value
    rep_ids = sorted((red_report.get("replica_layer_bounds") or {primary_rep: {}}).keys())
    if layer_diffs:
        pid_dur_ms, pid_info = _price_depth_varying_ops(
            eff_case, diff_ops_by_key, evaluation=evaluation, recipes=recipes,
            replica=primary_rep, replica_ids=rep_ids,
        )
        if any(info.get("l2_touched") for info in pid_info.values()):
            return EMPTY_SLOT
        rep_tracked = red_report.get("replica_tracked_op_elapsed_ms")
        tracked_elapsed = red_report.get("tracked_op_elapsed_ms") or {}
        first_rep = rep_ids[0] if rep_ids else primary_rep
        for l_key, diffs in layer_diffs.items():
            rep_ops = by_layer[skip_map[l_key]]
            for pos, (pid_r, _pid_l) in diffs.items():
                oid = rep_ops[pos].op_id
                for r_i in rep_ids:
                    obs_ms = (
                        rep_tracked.get((r_i, oid)) if rep_tracked is not None
                        else (tracked_elapsed.get(oid) if r_i == first_rep else None)
                    )
                    if (obs_ms is None
                            or abs(float(obs_ms) - float(pid_dur_ms[pid_r]))
                            > COHORT_CROSS_LAYER_OVERLAP_EPS_MS):
                        return EMPTY_SLOT
    else:
        pid_dur_ms, pid_info = {}, {}
    expanded_span = _verify_replica_bounds_and_expand(
        red_report, rep_layers, skip_map, probe_order, layer_diffs, pid_dur_ms,
        has_cross_dp_collective=has_cross_dp,
    )
    if not expanded_span.present:
        return EMPTY_SLOT
    total_ms, end_ms, expanded_ends_by_rep, skipped_dur_by_rep = expanded_span.value
    out = red_report.copy()
    if "execution" in out:
        ex = out["execution"].copy()
        ex["time_ms"] = end_ms
        _scale_fast_cohort_execution_counters(ex, deltas, skip_map, layer_diffs, pid_info)
        _reconstruct_cohort_step_summary(
            ex, red_report, by_layer, skip_map, expanded_ends_by_rep,
            by_layer_by_rep=by_layer_by_rep,
            graphs=graphs,
            body_key_by_op=body_key_by_op,
            skipped_dur_by_rep=skipped_dur_by_rep,
        )
        out["execution"] = ex
    _strip_internal_cohort_fields(out)
    out["duration_ms"] = total_ms
    out["complete_ms"] = end_ms
    out["fast_span_only"] = True
    return Slot.of(out)


def _accumulate_diff_counter_deltas(
    deltas: Mapping[Hashable, _LayerDelta],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    pid_reports: Mapping[_StagedPhysicalKey, _DiffOpReport],
    add_serviced: dict[str, float],
    add_busy: dict[str, float],
    add_work: dict[str, float],
    add_recipes: dict[str, int],
    add_exposed: dict[str, float],
) -> tuple[bool, int]:
    """Accumulate exact isolated diff-op counter adjustments across skipped layers."""
    extra_tasks = 0
    for l_key, diffs in layer_diffs.items():
        d_info = deltas.get(skip_map[l_key])
        if not d_info:
            return False, 0
        active_reps = max(1, int(d_info.get("active_rep_count", 1) or 1))
        for pid_r, pid_l in diffs.values():
            ir = pid_reports.get(pid_r)
            il = pid_reports.get(pid_l)
            if ir is None or il is None:
                return False, 0
            r_scale = float(active_reps) / float(max(1, int(ir.get("iso_rep_count", 1) or 1)))
            l_scale = float(active_reps) / float(max(1, int(il.get("iso_rep_count", 1) or 1)))
            for k in set(ir["serviced"]) | set(il["serviced"]):
                add_serviced[k] = add_serviced.get(k, 0.0) + float(il["serviced"].get(k, 0.0)) - float(ir["serviced"].get(k, 0.0))
            for k in set(ir["busy_ms"]) | set(il["busy_ms"]):
                add_busy[k] = add_busy.get(k, 0.0) + float(il["busy_ms"].get(k, 0.0)) - float(ir["busy_ms"].get(k, 0.0))
            for k in set(ir["work"]) | set(il["work"]):
                add_work[k] = add_work.get(k, 0.0) + l_scale * float(il["work"].get(k, 0.0)) - r_scale * float(ir["work"].get(k, 0.0))
            for k in set(ir["recipes"]) | set(il["recipes"]):
                add_recipes[k] = add_recipes.get(k, 0) + int(round(
                    l_scale * int(il["recipes"].get(k, 0)) - r_scale * int(ir["recipes"].get(k, 0))
                ))
            extra_tasks += int(round(
                l_scale * int(il.get("completed_tasks", 0)) - r_scale * int(ir.get("completed_tasks", 0))
            ))
            for cat in set(ir["exposed_breakdown_ms"]) | set(il["exposed_breakdown_ms"]):
                add_exposed[cat] = (
                    add_exposed.get(cat, 0.0)
                    + float(il["exposed_breakdown_ms"].get(cat, 0.0))
                    - float(ir["exposed_breakdown_ms"].get(cat, 0.0))
                )
    return True, extra_tasks


def _rebuild_full_cohort_counters(
    out: _GraphResult,
    deltas: Mapping[Hashable, _LayerDelta],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    total_ms: float,
    end_ms: float,
    *,
    layer_diffs: Mapping[_LayerKey, Mapping[int, _DiffPair]],
    pid_reports: Mapping[_StagedPhysicalKey, _DiffOpReport],
) -> bool:
    """Scale resources, execution counters and exposed breakdown by skipped cohort counts."""
    skip_counts: dict[tuple[str, int], int] = {}
    for rep_key in skip_map.values():
        skip_counts[rep_key] = skip_counts.get(rep_key, 0) + 1
    add_serviced: dict[str, float] = {}
    add_busy: dict[str, float] = {}
    add_work: dict[str, float] = {}
    add_recipes: dict[str, int] = {}
    add_exposed: dict[str, float] = {}
    add_tasks = 0
    for rk, cnt in skip_counts.items():
        d_info = deltas.get(rk)
        if not d_info:
            return False
        for k, v in (d_info.get("serviced") or {}).items():
            add_serviced[k] = add_serviced.get(k, 0.0) + cnt * float(v)
        for k, v in (d_info.get("busy_ms") or {}).items():
            add_busy[k] = add_busy.get(k, 0.0) + cnt * float(v)
        for k, v in (d_info.get("work") or {}).items():
            add_work[k] = add_work.get(k, 0.0) + cnt * float(v)
        for k, v in (d_info.get("recipes") or {}).items():
            add_recipes[k] = add_recipes.get(k, 0) + cnt * int(v)
        add_tasks += cnt * int(d_info.get("completed_tasks", 0) or 0)
    if layer_diffs:
        ok_diff, extra_tasks = _accumulate_diff_counter_deltas(
            deltas, skip_map, layer_diffs, pid_reports,
            add_serviced, add_busy, add_work, add_recipes, add_exposed,
        )
        if not ok_diff:
            return False
        add_tasks += extra_tasks

    if "resources" in out:
        existing_res = {str(row["resource"]) for row in out["resources"]}
        if any(abs(v) > COHORT_CROSS_LAYER_OVERLAP_EPS_MS and k not in existing_res and "stream_quota@" not in k for k, v in add_serviced.items()):
            return False
        new_res: list[_ResourceRow] = []
        for row in out["resources"]:
            rname = str(row["resource"])
            work_val = float(row["work"]) + add_serviced.get(rname, 0.0)
            rate_val = float(row["capacity_per_ms"])
            busy_val = float(row["busy_ms"]) + add_busy.get(rname, 0.0)
            new_row = row.copy()
            new_row["work"] = work_val
            new_row["capacity_bound_ms"] = work_val / rate_val if rate_val > 0.0 else float(row["capacity_bound_ms"])
            new_row["busy_ms"] = busy_val
            new_res.append(new_row)
        new_res.sort(key=lambda r: float(r["capacity_bound_ms"]), reverse=True)
        out["resources"] = new_res

    if "execution" in out:
        ex = out["execution"].copy()
        ex["time_ms"] = end_ms
        if isinstance(ex.get("serviced"), Mapping):
            sv = _execution_numbers(ex, "serviced", _report_float)
            for k, dv in add_serviced.items():
                if k in sv:
                    sv[k] = float(sv[k]) + dv
            ex["serviced"] = sv
        if isinstance(ex.get("resource_busy_ms"), Mapping):
            bm = _execution_numbers(ex, "resource_busy_ms", _report_float)
            for k, dv in add_busy.items():
                if k in bm:
                    bm[k] = float(bm[k]) + dv
            ex["resource_busy_ms"] = bm
        if "completed_tasks" in ex:
            ex["completed_tasks"] = _execution_count(ex, "completed_tasks") + add_tasks
        if isinstance(ex.get("work"), Mapping):
            wk = _execution_numbers(ex, "work", _report_float)
            for k, dv in add_work.items():
                wk[k] = float(wk.get(k, 0.0)) + dv
            ex["work"] = wk
        if isinstance(ex.get("recipes"), Mapping):
            rc = _execution_numbers(ex, "recipes", _report_int)
            for k, dv in add_recipes.items():
                rc[k] = int(rc.get(k, 0)) + dv
            ex["recipes"] = rc
        out["execution"] = ex

    basis = out.get("exposed_breakdown_basis")
    if basis is not None and basis.get("available"):
        if any(not deltas[rk].get("exposed_available") for rk in skip_counts):
            return False
        eb_ms = dict(out.get("exposed_breakdown_ms") or {})
        new_basis = dict(basis)
        waits = new_basis.get("causal_wait_ms")
        cw = dict(waits) if isinstance(waits, Mapping) else {}
        for rk, cnt in skip_counts.items():
            d_info = deltas[rk]
            for cat, val in (d_info.get("exposed_breakdown_ms") or {}).items():
                eb_ms[cat] = float(eb_ms.get(cat, 0.0)) + cnt * float(val)
            d_basis = d_info.get("exposed_breakdown_basis") or {}
            if "operator_intervals" in new_basis and "operator_intervals" in d_basis:
                new_basis["operator_intervals"] = _report_int(new_basis["operator_intervals"]) + cnt * _report_int(d_basis["operator_intervals"])
            if "realized_edges" in new_basis and "realized_edges" in d_basis:
                new_basis["realized_edges"] = _report_int(new_basis["realized_edges"]) + cnt * _report_int(d_basis["realized_edges"])
            d_cw = d_basis.get("causal_wait_ms")
            for wk_k in ("communication_rendezvous", "control_dispatch"):
                if wk_k in cw and isinstance(d_cw, Mapping) and wk_k in d_cw:
                    cw[wk_k] = _report_float(cw[wk_k]) + cnt * _report_float(d_cw[wk_k])
        for cat, dv in add_exposed.items():
            eb_ms[cat] = float(eb_ms.get(cat, 0.0)) + dv
        new_basis["duration_ms"] = total_ms
        if cw:
            new_basis["causal_wait_ms"] = cw
        out["exposed_breakdown_ms"] = eb_ms
        out["exposed_breakdown_pct"] = {
            cat: (100.0 * float(val) / total_ms if total_ms > 0.0 else 0.0)
            for cat, val in eb_ms.items()
        }
        out["exposed_breakdown_basis"] = new_basis
    return True


def _assemble_full_cohort_report(
    eff_case: Case,
    red_report: _GraphResult,
    body_key_by_op: Mapping[str, tuple[str, int]],
    by_layer: Mapping[tuple[str, int], Sequence[OpSpec]],
    rep_layers: set[tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    probe_order: Sequence[tuple[tuple[str, int], tuple[str, int]]],
    layer_diffs: Mapping[tuple[str, int], Mapping[int, _DiffPair]],
    diff_ops_by_key: Mapping[_StagedPhysicalKey, OpSpec],
    graphs: Mapping[int, Sequence[OpSpec]],
    *,
    evaluation: None | EvaluationContext,
    recipes: None | _ProgramSelection,
    primary_rep: int = 0,
    by_layer_by_rep: Mapping[int, Mapping[_LayerKey, Sequence[OpSpec]]],
) -> Slot[_GraphResult]:
    has_cross_dp = _graph_has_cross_dp_collective(eff_case, graphs)
    steady_deltas = _verify_cohort_steady_deltas(
        red_report, by_layer, skip_map, require_aligned=True,
        has_cross_dp_collective=has_cross_dp,
    )
    if not steady_deltas.present:
        return EMPTY_SLOT
    deltas = steady_deltas.value
    red_timeline = red_report.get("timeline") or ()
    tl_by_rep_layer: dict[int, dict[tuple[str, int], list[_TimelineRow]]] = {}
    non_body_by_rep: dict[int, list[tuple[float, float]]] = {}
    for row in red_timeline:
        rep_i = int(row.get("replica", primary_rep) or 0)
        bkey = body_key_by_op.get(row["op_id"])
        if bkey is not None:
            tl_by_rep_layer.setdefault(rep_i, {}).setdefault(bkey, []).append(row)
        else:
            non_body_by_rep.setdefault(rep_i, []).append((float(row["ready_ms"]), float(row["complete_ms"])))
    rep_targets = sorted(set(skip_map.values()))
    ordered_rep_layers = sorted(rep_layers)
    for rep_i, rep_tl_layers in tl_by_rep_layer.items():
        if _has_cross_layer_overlap(rep_tl_layers, ordered_rep_layers):
            return EMPTY_SLOT
        scope_ivs: dict[str, list[tuple[float, float]]] = {}
        rep_ivs_by_scope: dict[str, list[tuple[float, float]]] = {}
        for lk, lk_rows in rep_tl_layers.items():
            iv = (min(float(r["ready_ms"]) for r in lk_rows), max(float(r["complete_ms"]) for r in lk_rows))
            scope_ivs.setdefault(lk[0], []).append(iv)
            if lk in rep_targets:
                rep_ivs_by_scope.setdefault(lk[0], []).append(iv)
        nb_ivs = non_body_by_rep.get(rep_i, [])
        for sc, rep_ivs in rep_ivs_by_scope.items():
            other_ivs = list(nb_ivs)
            for other_sc, ivs in scope_ivs.items():
                if other_sc != sc:
                    other_ivs.extend(ivs)
            if _has_non_body_overlap(other_ivs, rep_ivs):
                return EMPTY_SLOT
    primary_tl_rep = primary_rep if primary_rep in tl_by_rep_layer else next(iter(tl_by_rep_layer), primary_rep)
    tl_by_layer = tl_by_rep_layer.get(primary_tl_rep, {})
    pid_reports: dict[_StagedPhysicalKey, _DiffOpReport] = {}
    pid_dur_ms: dict[_StagedPhysicalKey, float] = {}
    if layer_diffs:
        if not deltas:
            return EMPTY_SLOT
        replica_ids = tuple(sorted(int(r) for r in (red_report.get("replicas") or (primary_rep,))))
        pid_reports = _price_depth_varying_op_reports(
            eff_case, diff_ops_by_key, replica_ids, evaluation=evaluation, recipes=recipes,
        )
        if not _verify_full_cohort_diff_ops(
            red_report, tl_by_layer, by_layer, skip_map, layer_diffs, pid_reports,
        ):
            return EMPTY_SLOT
        pid_dur_ms = {k: float(v["duration_ms"]) for k, v in pid_reports.items()}
    if red_report.get("replica_layer_bounds"):
        expanded_span = _verify_replica_bounds_and_expand(
            red_report, rep_layers, skip_map, probe_order, layer_diffs, pid_dur_ms,
            has_cross_dp_collective=has_cross_dp,
        )
        if not expanded_span.present:
            return EMPTY_SLOT
        total_ms, end_ms, expanded_ends_by_rep, skipped_dur_by_rep = expanded_span.value
    else:
        total_ms = float(red_report["duration_ms"])
        skip_durs_single: dict[tuple[str, int], float] = {}
        for l_key, rep_key in skip_map.items():
            rows_rep = tl_by_layer.get(rep_key, ())
            if not rows_rep:
                return EMPTY_SLOT
            delta = sum(
                float(pid_dur_ms[pid_l]) - float(pid_dur_ms[pid_r])
                for pid_r, pid_l in layer_diffs.get(l_key, {}).values()
            )
            layer_ms = (
                max(float(r["complete_ms"]) for r in rows_rep)
                - min(float(r["ready_ms"]) for r in rows_rep)
            ) + delta
            skip_durs_single[l_key] = layer_ms
            total_ms += layer_ms
        end_ms = float(red_report.get("input_ready_ms", 0.0) or 0.0) + total_ms
        expanded_ends_by_rep = {int(r): end_ms for r in (red_report.get("replicas") or (primary_rep,))}
        skipped_dur_by_rep = {int(r): skip_durs_single for r in expanded_ends_by_rep}
    out = red_report.copy()
    if deltas and not _rebuild_full_cohort_counters(
        out, deltas, skip_map, total_ms, end_ms,
        layer_diffs=layer_diffs, pid_reports=pid_reports,
    ):
        return EMPTY_SLOT
    if "execution" in out:
        ex = out["execution"].copy()
        ex["time_ms"] = end_ms
        _reconstruct_cohort_step_summary(
            ex, red_report, by_layer, skip_map, expanded_ends_by_rep,
            by_layer_by_rep=by_layer_by_rep,
            graphs=graphs,
            body_key_by_op=body_key_by_op,
            skipped_dur_by_rep=skipped_dur_by_rep,
        )
        out["execution"] = ex
    _strip_internal_cohort_fields(out)
    out["duration_ms"] = total_ms
    out["complete_ms"] = end_ms
    orig_ops_by_rep = {int(r): {op.op_id: op for op in r_ops} for r, r_ops in graphs.items()}
    expanded = _expand_cohort_timeline(
        red_timeline, body_key_by_op, by_layer, skip_map, layer_diffs, pid_dur_ms,
        orig_ops_by_id=orig_ops_by_rep.get(primary_rep, {}),
        by_layer_by_rep=by_layer_by_rep,
        orig_ops_by_rep=orig_ops_by_rep,
    )
    out["timeline"] = expanded
    n_reps = max(1, len(red_report.get("replicas") or (primary_rep,)))
    skipped_non_barrier = sum(
        1 for l_key in skip_map for op in by_layer[l_key] if op.family != "barrier"
    )
    out["operator_occurrences"] = int(red_report.get("operator_occurrences", 0)) + n_reps * skipped_non_barrier
    return Slot.of(out)


def _overlapping_rep_scopes(
    red_report: _GraphResult,
    body_key_by_op: Mapping[str, tuple[str, int]],
    rep_layers: set[tuple[str, int]],
    skip_map: Mapping[tuple[str, int], tuple[str, int]],
    primary_rep: int,
) -> frozenset[str]:
    """Identify skipped scopes whose representative layers overlap non-body or other-scope ops."""
    rep_targets = set(skip_map.values())
    bad_scopes: set[str] = set()
    rep_bounds_by_rep = red_report.get("replica_layer_bounds")
    if rep_bounds_by_rep:
        non_body_by_rep = red_report.get("replica_non_body_bounds")
        if non_body_by_rep is None:
            non_body_by_rep = {0: red_report.get("non_body_bounds") or []}
        for rep_i, bounds in rep_bounds_by_rep.items():
            scope_ivs: dict[str, list[tuple[float, float]]] = {}
            rep_ivs_by_scope: dict[str, list[tuple[float, float]]] = {}
            for l_key in sorted(rep_layers):
                entry = bounds.get(l_key)
                if entry is None:
                    continue
                iv = (float(entry[1]), float(entry[2]))
                scope_ivs.setdefault(l_key[0], []).append(iv)
                if l_key in rep_targets:
                    rep_ivs_by_scope.setdefault(l_key[0], []).append(iv)
            nb_ivs = list(non_body_by_rep.get(rep_i, ()))
            for sc, rep_ivs in rep_ivs_by_scope.items():
                other = list(nb_ivs)
                for other_sc, ivs in scope_ivs.items():
                    if other_sc != sc:
                        other.extend(ivs)
                if _has_non_body_overlap(other, rep_ivs):
                    bad_scopes.add(sc)
        return frozenset(bad_scopes)
    red_timeline = red_report.get("timeline") or ()
    tl_by_rep_layer: dict[int, dict[tuple[str, int], list[_TimelineRow]]] = {}
    non_body_tl: dict[int, list[tuple[float, float]]] = {}
    for row in red_timeline:
        rep_i = int(row.get("replica", primary_rep) or 0)
        bkey = body_key_by_op.get(row["op_id"])
        if bkey is not None:
            tl_by_rep_layer.setdefault(rep_i, {}).setdefault(bkey, []).append(row)
        else:
            non_body_tl.setdefault(rep_i, []).append((float(row["ready_ms"]), float(row["complete_ms"])))
    for rep_i, rep_tl in tl_by_rep_layer.items():
        scope_ivs = {}
        rep_ivs_by_scope = {}
        for lk, lk_rows in rep_tl.items():
            iv = (min(float(r["ready_ms"]) for r in lk_rows), max(float(r["complete_ms"]) for r in lk_rows))
            scope_ivs.setdefault(lk[0], []).append(iv)
            if lk in rep_targets:
                rep_ivs_by_scope.setdefault(lk[0], []).append(iv)
        nb_ivs = non_body_tl.get(rep_i, [])
        for sc, rep_ivs in rep_ivs_by_scope.items():
            other = list(nb_ivs)
            for other_sc, ivs in scope_ivs.items():
                if other_sc != sc:
                    other.extend(ivs)
            if _has_non_body_overlap(other, rep_ivs):
                bad_scopes.add(sc)
    return frozenset(bad_scopes)


def _execute_native_cohort_attempt(
    eff_case: Case,
    graphs: Mapping[int, Sequence[OpSpec]],
    plan: LayerCohortPlan,
    *,
    reuse_preceding_warmup: bool,
    recipes: None | _ProgramSelection,
    external_inputs: None | Mapping[str, float],
    include_submission: bool,
    trace_limit: int,
    evaluation: None | EvaluationContext,
    fast_span_only: bool,
    stream_plans: None | Mapping[int, StreamPlan] | Sequence[StreamPlan],
    request_views: None | Mapping[int, Sequence[RequestView]],
    padded_tokens: int,
    sequence_layout: str,
    timeline_replicas: None | Sequence[int] = None,
    exclude_scopes: frozenset[str] = frozenset(),
) -> _CohortAttempt:
    from mindie_agent.sim.prediction.body_defaults import TargetGraphSet
    from mindie_agent.sim.prediction.graph_analysis import graph_costs

    primary_rep = min(graphs)
    planned = _plan_native_cohort_reduction(
        eff_case, graphs[primary_rep], plan,
        reuse_preceding_warmup=reuse_preceding_warmup,
        exclude_scopes=exclude_scopes,
    )
    if not planned.present:
        return EMPTY_SLOT, False, frozenset()
    (
        body_key_by_op, by_layer, rep_layers, skip_map, op_rep_map,
        layer_diffs, diff_ops_by_key, active_reused,
    ) = planned.value
    probe_order_slot = _build_cohort_probe_order(rep_layers, skip_map)
    if not probe_order_slot.present:
        return EMPTY_SLOT, False, frozenset()
    probe_order = probe_order_slot.value
    struct_proof = _prove_structural_equivalence(
        graphs, body_key_by_op, skip_map, layer_diffs,
        include_submission=include_submission, external_inputs=external_inputs,
    )
    if not struct_proof.proven:
        return EMPTY_SLOT, False, frozenset()
    reduced = _reduce_replica_graphs(
        graphs, body_key_by_op, rep_layers, set(external_inputs or ()),
    )
    if not reduced.present:
        return EMPTY_SLOT, False, frozenset()
    reduced_map = reduced.value
    by_layer_by_rep: dict[int, dict[tuple[str, int], list[OpSpec]]] = {}
    for rep_i, r_ops in graphs.items():
        r_layers: dict[tuple[str, int], list[OpSpec]] = {}
        for op in r_ops:
            bkey = body_key_by_op.get(op.op_id)
            if bkey is not None:
                r_layers.setdefault(bkey, []).append(op)
        by_layer_by_rep[int(rep_i)] = r_layers
    reduced_arg: Mapping[int, Sequence[OpSpec]] = (
        TargetGraphSet(
            reduced_map,
            kernels=graphs.effective_kernels,
            selection=graphs.default_selection,
        )
        if isinstance(graphs, TargetGraphSet) else reduced_map
    )
    probe_sinks = _build_cohort_probe_sinks(by_layer, probe_order)
    track_ids = tuple(sorted({
        by_layer[skip_map[l_key]][pos].op_id
        for l_key, diffs in layer_diffs.items()
        for pos in diffs
    }))
    red_report = graph_costs(
        eff_case, reduced_arg, recipes=recipes, external_inputs=external_inputs,
        include_submission=include_submission, isolated=False,
        trace_limit=trace_limit, compact=False, evaluation=evaluation,
        fast_span_only=fast_span_only, stream_plans=stream_plans,
        request_views=request_views, padded_tokens=padded_tokens,
        sequence_layout=sequence_layout,
        timeline_replicas=(None if fast_span_only else timeline_replicas),
        layer_span_body_ids=body_key_by_op, fast_track_op_ids=track_ids,
        cohort_probe_order=probe_order, cohort_probe_sinks=probe_sinks,
    )
    if fast_span_only:
        assembled = _assemble_fast_cohort_report(
            eff_case, red_report, body_key_by_op, by_layer, rep_layers, skip_map, probe_order,
            layer_diffs, diff_ops_by_key, graphs, evaluation=evaluation, recipes=recipes,
            primary_rep=primary_rep, by_layer_by_rep=by_layer_by_rep,
        )
    else:
        assembled = _assemble_full_cohort_report(
            eff_case, red_report, body_key_by_op, by_layer, rep_layers,
            skip_map, probe_order, layer_diffs, diff_ops_by_key, graphs,
            evaluation=evaluation, recipes=recipes,
            primary_rep=primary_rep, by_layer_by_rep=by_layer_by_rep,
        )
    if assembled.present:
        return Slot.of((assembled.value, reduced_map, op_rep_map)), False, frozenset()
    deltas = red_report.get("cohort_layer_deltas")
    l2_warmup_miss = bool(
        reuse_preceding_warmup and active_reused and isinstance(deltas, Mapping) and deltas
        and any(rk in deltas and not deltas[rk].get("l2_steady") for rk in active_reused)
    )
    skipped_scopes = {lk[0] for lk in skip_map}
    overlap_scopes = (
        _overlapping_rep_scopes(red_report, body_key_by_op, rep_layers, skip_map, primary_rep)
        if len(skipped_scopes) > 1 else frozenset()
    )
    if overlap_scopes and not (skipped_scopes - overlap_scopes):
        overlap_scopes = frozenset()
    return EMPTY_SLOT, l2_warmup_miss, overlap_scopes


def execute_native_cohort_graph(
    eff_case: Case,
    graphs: Mapping[int, Sequence[OpSpec]],
    *,
    cohort_plan: None | LayerCohortPlan = None,
    recipes: None | _ProgramSelection = None,
    external_inputs: None | Mapping[str, float] = None,
    include_submission: bool = False,
    isolated: bool = False,
    trace_limit: int = 0,
    compact: bool = False,
    evaluation: None | EvaluationContext = None,
    fast_span_only: bool = False,
    stream_plans: None | Mapping[int, StreamPlan] | Sequence[StreamPlan] = None,
    request_views: None | Mapping[int, Sequence[RequestView]] = None,
    padded_tokens: int = 0,
    sequence_layout: str = "",
    timeline_replicas: None | Sequence[int] = None,
) -> _CohortReplay | tuple[_GraphResult, None, dict[str, str]]:
    """Execute native ``0..L-1 + final`` graphs via certified cohort reduction on ONE Engine.

    Never mutates ``model.layers`` or ``layer_plans``.  Falls back cleanly to
    literal full-depth ``graph_costs`` whenever ``TransitionEquivalenceProof``
    cannot certify exact intra-layer DAG isomorphism, synchronous layer cuts,
    invariant L2 residency fingerprints, and zero cross-layer overlap.
    """
    from mindie_agent.sim.prediction.graph_analysis import graph_costs

    def _literal_run() -> tuple[_GraphResult, None, dict[str, str]]:
        rep = graph_costs(
            eff_case, graphs, recipes=recipes, external_inputs=external_inputs,
            include_submission=include_submission, isolated=isolated,
            trace_limit=trace_limit, compact=compact, evaluation=evaluation,
            fast_span_only=fast_span_only, stream_plans=stream_plans,
            request_views=request_views, padded_tokens=padded_tokens,
            sequence_layout=sequence_layout, timeline_replicas=timeline_replicas,
        )
        return rep, None, {}

    if isolated or compact or not graphs:
        return _literal_run()
    plan = cohort_plan if cohort_plan is not None else discover_layer_cohorts(eff_case)

    def _attempt(
        *, reuse_preceding_warmup: bool, exclude_scopes: frozenset[str] = frozenset(),
    ) -> _CohortAttempt:
        return _execute_native_cohort_attempt(
            eff_case, graphs, plan, reuse_preceding_warmup=reuse_preceding_warmup,
            exclude_scopes=exclude_scopes, recipes=recipes, external_inputs=external_inputs,
            include_submission=include_submission, trace_limit=trace_limit, evaluation=evaluation,
            fast_span_only=fast_span_only, stream_plans=stream_plans, request_views=request_views,
            padded_tokens=padded_tokens, sequence_layout=sequence_layout, timeline_replicas=timeline_replicas,
        )

    assembled, l2_warmup_miss, overlap_scopes = _attempt(reuse_preceding_warmup=True)
    if assembled.present:
        return assembled.value
    if overlap_scopes:
        assembled, l2_warmup_miss, _ = _attempt(
            reuse_preceding_warmup=True,
            exclude_scopes=overlap_scopes,
        )
        if assembled.present:
            return assembled.value
    if l2_warmup_miss:
        assembled, _, overlap_retry = _attempt(
            reuse_preceding_warmup=False,
            exclude_scopes=overlap_scopes,
        )
        if assembled.present:
            return assembled.value
        if overlap_retry and not overlap_scopes:
            assembled, _, _ = _attempt(
                reuse_preceding_warmup=False,
                exclude_scopes=overlap_retry,
            )
            if assembled.present:
                return assembled.value
    return _literal_run()
