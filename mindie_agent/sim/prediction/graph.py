# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Graph capture as a software dispatch policy.

[Role] Select declared capture sizes and mark contiguous captured regions.
[Invariants] Capture changes padding and submissions, not model semantics.
  Measured timing rows never determine whether a capture exists.
[Timeouts & Locks] Linear traversal of one active operator graph.
[Side-Effect Policy] Returns new records, no compiler or device interaction.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
)

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec

from .execution.capture_barriers import capture_eligibility

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import CaptureBoundaryPolicy, CoreCaptureMode
    from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility
    from mindie_agent.sim.schema.workload import RequestView

TOLERANCE = 1e-12
SHAPE_TRAILING_DIMS = 3
ROWS_DIM = -3
COLS_DIM = -2


def annotate_geometry(
    ops: Iterable[OpSpec], *, active_rows: int, physical_rows: int,
) -> tuple[OpSpec, ...]:
    """Capture dimensions describe the call, independently of kernel slicing.

    Full capture may pad the call's local rows to a bucket.  A declared matrix
    epilogue whose vector work still describes the active rows is scaled to the
    physical padded rows here, so the typed epilogue identity and its declared
    work stay consistent.  Integer work for the active call is unchanged.
    """
    annotated = []
    active = Slot.of(active_rows)
    physical = Slot.of(physical_rows)
    for op in ops:
        shape = tuple(op.local_shape)
        if (len(shape) >= SHAPE_TRAILING_DIMS
                and active_rows and physical_rows
                and int(active_rows) != int(physical_rows)):
            epilogue = op.quant.matrix_epilogue
            operations = epilogue.value.operations_per_output if epilogue.present else 0.0
            _rows, cols = int(shape[ROWS_DIM]), int(shape[COLS_DIM])
            if operations > 0 and cols > 0:
                active_work = operations * int(active_rows) * cols
                physical_work = operations * int(physical_rows) * cols
                if (math.isclose(float(op.vector_ops), active_work,
                                 rel_tol=TOLERANCE, abs_tol=TOLERANCE)
                        and not math.isclose(float(op.vector_ops), physical_work,
                                             rel_tol=TOLERANCE,
                                             abs_tol=TOLERANCE)):
                    op = replace(op, vector_ops=physical_work)
        capture = op.capture_replay
        annotated.append(op.with_capture(replace(
            capture,
            bucket=capture.bucket if capture.bucket.present or not physical_rows else physical,
            graph_active_query_rows=active, graph_physical_query_rows=physical,
        )))
    return tuple(annotated)


def _capture_invocation(
    op: OpSpec, runtime: Software, scope: str, invocation_id: str,
) -> str:
    capture = op.capture_replay
    if capture.producer_scope != "draft":
        return invocation_id
    if not capture.draft_step.present:
        raise ModelingError(f"draft_capture_step_required:{op.op_id}")
    step = capture.draft_step.value
    method = declared_field(runtime.metadata, "spec_method").value_or("") or declared_field(runtime.metadata, "draft_mode").value_or("")
    runner_v2 = declared_field(runtime.metadata, "model_runner_v2").value_or(True)
    # The v2 target-dependent AR speculator captures _prefill and
    # _multi_step_decode separately. Piecewise calls its model for each step.
    if (scope == "full" and runner_v2
            and method in ("mtp", "eagle", "eagle3")
            and not capture.spec_module_idx.present and step > 0):
        return f"{invocation_id}.{op.phase}.multi_step"
    return f"{invocation_id}.{op.phase}.step_{step}"


def _clear_mutable_task_update(op: OpSpec) -> OpSpec:
    if op.capture.present and op.capture.value.requires_mutable_task_update.present:
        op = op.with_capture(replace(op.capture.value, requires_mutable_task_update=EMPTY_SLOT))
    return op


class GraphPolicy:
    @staticmethod
    def boundary(runtime: Software) -> CaptureBoundaryPolicy | None:
        essence = runtime.engine_feature_essence
        return essence.value.capture if essence.present else None

    @classmethod
    def decode_mode(cls, runtime: Software) -> str:
        policy = cls.boundary(runtime)
        if policy is not None:
            modes: dict[str, CoreCaptureMode] = {}
            modes.update(policy.mode_by_phase)
            mode = modes.get("decode", policy.mode)
            return {"eager": "none", "full": "full", "piecewise": "piecewise", "mixed": "full_and_piecewise"}[mode]
        if runtime.supports_full_decode_capture and runtime.supports_piecewise_capture:
            return "full_and_piecewise"
        return runtime.effective_capture_scope("decode")

    def select_boundary(
        self, views: Sequence[RequestView], policy: CaptureBoundaryPolicy,
    ) -> tuple[int | None, str]:
        modes: dict[str, CoreCaptureMode] = {}
        modes.update(policy.mode_by_phase)
        phases = {view.phase for view in views}
        selected = {modes.get(phase, policy.mode) for phase in phases}
        if not selected or selected == {"eager"} or policy.eligibility == "eager_only":
            return None, "none"
        tokens = sum(view.q_len for view in views)
        uniform = len({view.q_len for view in views}) == 1
        max_query_len = max(view.q_len for view in views)
        candidates = []
        capacity_exceeded = False
        for buckets in policy.bucket_sets:
            if len(phases) > 1 and not buckets.allow_mixed:
                continue
            if buckets.units == "requests" and not uniform and not buckets.allow_ragged:
                continue
            if buckets.units == "latent_tokens" and phases != {"denoise_step"}:
                continue
            stride = max_query_len if buckets.units == "requests" else 1
            active = len(views) if buckets.units == "requests" else tokens
            if buckets.units == "verify_slots":
                if phases != {"decode"}:
                    continue
                active = len(views) * buckets.verify_stride
            if buckets.max_slots != "unbounded" and max(active, tokens) > buckets.max_slots:
                capacity_exceeded = True
                continue
            bucket: int | Literal["unbounded"] | None
            if buckets.buckets:
                bucket = min((size for size in buckets.buckets if size >= active), default=None)
            elif buckets.padding == "next_power_of_two":
                bucket = 1 << max(0, active - 1).bit_length()
            elif buckets.padding == "pad_to_max_batch":
                bucket = buckets.max_slots
            elif buckets.shape_signature_buckets:
                facts = {"tokens": tokens, "requests": len(views), "latent_tokens": tokens,
                         "query_tokens": max_query_len,
                         "context_tokens": max(view.context for view in views)}
                if not any(all(facts.get(dim.axis.value) == dim.extent for dim in signature.dimensions)
                           for signature in buckets.shape_signature_buckets):
                    continue
                bucket = active
            else:
                bucket = active
            if bucket is None or bucket == "unbounded" or bucket < active:
                continue
            capacity = bucket * stride
            if buckets.max_slots != "unbounded" and max(bucket, capacity) > buckets.max_slots:
                capacity_exceeded = True
                continue
            candidates.append(capacity)
        selected_bucket = min(candidates, default=None) if policy.bucket_sets else tokens
        if selected_bucket is None:
            if policy.fallback_mode == "reject":
                raise ModelingError("capture_bucket_unavailable")
            if policy.fallback_mode == "piecewise" and not capacity_exceeded:
                return tokens, "piecewise"
            return None, "none"
        full = selected <= {"full", "mixed"} and policy.eligibility != "piecewise_cut_at_comm_or_attn"
        return selected_bucket, "full" if full else "piecewise"

    def select(self, views: tuple[RequestView, ...], runtime: Software) -> tuple[int | None, str]:
        policy = self.boundary(runtime)
        if policy is not None:
            return self.select_boundary(views, policy)
        if (not views or runtime.graph_mode.lower() in {"none", "off", "eager", "disabled"}
                or runtime.ep_alltoall_high_throughput):
            return None, "none"
        tokens = sum(view.q_len for view in views)
        decode = all(view.phase == "decode" for view in views)
        uniform = len({view.q_len for view in views}) == 1
        hybrid = runtime.captured_execution_mode == "FULL_AND_PIECEWISE"
        full = (runtime.supports_full_decode_capture and uniform if decode else
                runtime.supports_full_prefill_capture and not hybrid)
        if full:
            request_sizes = runtime.decode_cudagraph_capture_request_sizes
            if decode and request_sizes:
                size = min((size for size in request_sizes if size >= len(views)), default=None)
                if size is not None:
                    return size * views[0].q_len, "full"
            else:
                lowerings = runtime.kernels.get("lowerings", {})
                if decode and tokens > 0 and not isinstance(lowerings, dict):
                    raise AttributeError(f"'{type(lowerings).__name__}' object has no attribute 'get'")
                q_unit = (views[0].q_len if decode and tokens > 0
                          and isinstance(lowerings, dict) and lowerings.get("gdn_decode")
                          and not any(view.padding for view in views) else 1)
                sizes = runtime.graph_capture_keys or runtime.graph_buckets
                bucket = min((size for size in sizes if size >= tokens and size % q_unit == 0),
                             default=None)
                if bucket is not None:
                    return bucket, "full"
        if runtime.supports_piecewise_capture:
            bucket = min((size for size in runtime.piecewise_capture_keys if size >= tokens), default=None)
            if bucket is not None:
                return bucket, "piecewise"
        return None, "none"

    def apply(
        self, ops: tuple[OpSpec, ...], scope: str, runtime: Software, *,
        pool_key: str = "body", invocation_id: str = "body", phase: str | None = None,
    ) -> tuple[OpSpec, ...]:
        ops = tuple(ops)
        if scope == "none":
            return tuple(
                _clear_mutable_task_update(op)
                for op in ops
            )
        policy = self.boundary(runtime)
        split = set(runtime.splitting_ops.value) if runtime.splitting_ops.present else {
            "attention", "attention_qk", "attention_pv", "attention_softmax", "attention_merge",
        }

        phase_modes: dict[str, CoreCaptureMode] = {}
        if policy:
            phase_modes.update(policy.mode_by_phase)

        def admission(op: OpSpec, mode: str) -> tuple[CaptureEligibility, bool]:
            item = capture_eligibility(op, mode)
            capture = op.capture_replay
            reasons = policy.break_reasons if policy else ()
            rewrite = op.execution.rewrite
            program = op.execution.lowering.program_execution
            op_phase = phase or op.phase
            broken = (
                (policy is not None and phase_modes.get(op_phase, policy.mode) == "eager")
                or (capture.producer_scope == "draft"
                    and capture.graph_captured.value_or(True) is False)
                or ("collective_comm_boundary" in reasons and bool(op.link_bytes))
                or ("host_control_flow_sync" in reasons and capture.host_sync.value_or(False))
                or ("sparse_indexer_topk" in reasons and "topk" in op.family)
                or ("recurrent_checkpoint_branch" in reasons and program.present and bool(program.value.state_effects))
                or ("dynamic_ragged_attention" in reasons and op.family in split
                    and rewrite.present and rewrite.value.ragged.value_or(False))
                or (policy is not None and policy.eligibility == "static_shapes_no_host_sync"
                    and (capture.host_sync.value_or(False) or (rewrite.present and rewrite.value.dynamic_shape.value_or(False))))
                or (policy is not None and policy.eligibility == "piecewise_cut_at_comm_or_attn"
                    and bool(op.link_bytes))
            )
            return item, item.graph_capturable and not (broken or capture.capture_ineligible.value_or(False) or capture.capture_blocker.present)

        calls: dict[tuple[int, str], list[OpSpec]] = {}
        for op in ops:
            invocation = _capture_invocation(op, runtime, scope, invocation_id)
            calls.setdefault((op.stage, invocation), []).append(op)
        admissions = {}
        for (_, invocation), members in calls.items():
            mode = scope
            eligibility = tuple(admission(op, mode) for op in members)
            blocked = mode == "full" and any(not allowed for _, allowed in eligibility)
            if blocked and policy is not None:
                if policy.fallback_mode == "reject":
                    raise ModelingError("capture_full_region_ineligible")
                if policy.fallback_mode == "piecewise" or any(
                        phase_modes.get(phase or op.phase, policy.mode) == "mixed" for op in members):
                    mode = "piecewise"
                    blocked = False
                    eligibility = tuple(admission(op, mode) for op in members)
            for op, (item, allowed) in zip(members, eligibility, strict=True):
                selected = (invocation if mode == scope else
                            _capture_invocation(op, runtime, mode, invocation_id))
                admissions[op.op_id] = selected, mode, blocked, item, allowed
        overrides = {op_id: region for region in policy.region_overrides for op_id in region.member_op_ids} if policy else {}
        segment, previous = 0, None
        result = []
        for op in ops:
            invocation, mode, full_blocked, item, allowed = admissions[op.op_id]
            capture = op.capture_replay
            split_source = capture.capture_split_source
            inherited_split = (split_source.value.family.value, split_source.value.recipe) if split_source.present else ()
            captured = not full_blocked and allowed and (
                mode == "full" or split.isdisjoint(
                    (op.family, op.recipe, *inherited_split)
                )
            )
            override = overrides.get(op.op_id)
            if override is not None:
                captured = allowed and override.mode != "eager"
            boundary = op.stage, invocation, captured
            if boundary != previous:
                segment += 1
            capture_key = override.segment_key if override else CaptureSegmentKey(pool_key, invocation, segment)
            mode = override.mode if override else mode
            # FIA/MLA rebinds sequence lengths and block table for each replay
            # (vllm-ascend/vllm_ascend/attention/attention_v1.py:516-524,777-805; mla_v1.py:3222).
            view = op.execution.attention.attention_tensor_view
            view_kind = view.value.kind.text_or("") if view.present else ""
            paged_decode = (mode == "full" and (phase or op.phase) == "decode" and op.family == "attention"
                            and view_kind in ("paged_gqa", "paged_latent", "dense_paged_latent"))
            mutable = captured and (item.requires_mutable_task_update or paged_decode)
            capture = replace(
                capture,
                graph_captured=Slot.of(captured),
                segment=Slot.of(capture_key),
                requires_mutable_task_update=Slot.of(True) if mutable else EMPTY_SLOT,
            )
            if policy is not None:
                capture = replace(
                    capture,
                    mode=Slot.of(("aclgraph_full" if mode == "full" else "aclgraph_piecewise") if captured else "eager"),
                    graph_replay_scope=Slot.of(op_enums.parse_graph_replay_scope("none" if full_blocked else mode)),
                )
            result.append(op.with_capture(capture))
            previous = boundary
        return tuple(result)


def _check_geometry(phase: str, tokens: int, sequences: int, context: int, scope: str) -> None:
    if phase not in {"prefill", "decode"}:
        raise ValueError("operator_analysis_requires_prefill_or_decode")
    _check_positive_geometry(tokens, sequences, context, scope)


def graph_padded_idle(case: Case, phase: str, counts: Mapping[int, int]) -> bool:
    """Whether a genuine declared graph protocol physically pads zero lanes.

    This is source/runtime selection, not a caller flag: full decode capture
    with declared keys (or an explicit piecewise capture) runs captured graph
    rows even when the logical lane count is zero.  Eager/none keeps zero work.
    """
    if (phase != "decode" or not counts
            or not any(int(v) > 0 for v in counts.values())
            or all(int(v) > 0 for v in counts.values())):
        return False
    runtime = case.runtime
    if str(runtime.graph_mode).lower() in {"none", "off", "eager", "disabled", "auto"}:
        return False
    if runtime.ep_alltoall_high_throughput:
        return False
    full_keys = (runtime.decode_cudagraph_capture_request_sizes
                 or runtime.graph_capture_keys or runtime.graph_buckets)
    return bool((runtime.supports_full_decode_capture and full_keys)
                or (runtime.supports_piecewise_capture and runtime.piecewise_capture_keys))


DEFAULT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_ENTRIES = 128
FREEZE_TAG_LIST = "__list__"
FREEZE_TAG_MAP = "__map__"
FREEZE_TAG_SET = "__set__"
FREEZE_TAG_REPR = "__repr__"

_Value = TypeVar("_Value")
_Template = TypeVar("_Template")
_Freezable: TypeAlias = "Hashable | Mapping[str, _Freezable] | Sequence[_Freezable] | Set[_Freezable]"


def freeze_value(value: _Value) -> Hashable:
    """Convert nested metadata into a hashable, deeply immutable projection."""
    match value:
        case None | str() | int() | float() | bytes():
            return value
        case Mapping():
            fields: Mapping[Hashable, _Freezable] = value
            pairs = [(str(key), freeze_value(item)) for key, item in fields.items()]
            pairs.sort(key=_frozen_pair_key)
            return FREEZE_TAG_MAP, tuple(pairs)
        case list() | tuple():
            items: Sequence[_Freezable] = value
            return FREEZE_TAG_LIST, tuple(freeze_value(item) for item in items)
        case set() | frozenset():
            members: Set[_Freezable] = value
            return FREEZE_TAG_SET, tuple(sorted((freeze_value(item) for item in members), key=repr))
    try:
        if _hashable(value):
            return value
    except TypeError:
        return FREEZE_TAG_REPR, type(value).__name__, repr(value)
    raise AssertionError("graph_value_hashability_check_failed")


def _frozen_pair_key(pair: tuple[str, Hashable]) -> str:
    return pair[0]


def _hashable(value: _Value) -> TypeGuard[Hashable]:
    hash(value)
    return True


@dataclass(frozen=True)
class GraphKey:
    """Hashable semantic identity of one frontend graph template."""

    scope: str
    signature: Hashable
    selection: Hashable = ()

    def to_dict(self) -> dict[str, Hashable]:
        return {"scope": self.scope, "signature": self.signature,
                "selection": self.selection}


@dataclass
class SemanticGraphCache(Generic[_Template]):
    """Bounded caller-owned LRU of immutable semantic graph templates."""

    max_bytes: int = DEFAULT_MAX_BYTES
    max_entries: int = DEFAULT_MAX_ENTRIES
    _entries: OrderedDict[GraphKey, _Template] = field(default_factory=OrderedDict, repr=False)
    _sizes: dict[GraphKey, int] = field(default_factory=dict, repr=False)
    _bytes: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    oversized: int = 0

    def __post_init__(self) -> None:
        if self.max_bytes < 1 or self.max_entries < 1:
            raise ModelingError("semantic_graph_cache_budget_invalid")

    @property
    def total_bytes(self) -> int:
        return int(self._bytes)

    @property
    def entries(self) -> int:
        return len(self._entries)

    def _size(self, value: _Template) -> int:
        frozen = freeze_value(value)
        return len(json.dumps(frozen, default=repr).encode("utf-8"))

    def _evict(self) -> None:
        while (self._entries
               and (len(self._entries) > self.max_entries
                    or self._bytes > self.max_bytes)):
            key, _template = self._entries.popitem(last=False)
            self._bytes -= self._sizes.pop(key, 0)
            self.evictions += 1

    def get_or_build(self, key: GraphKey, builder: Callable[[], _Template]) -> _Template:
        cached = self._entries.get(key)
        if cached is not None:
            self._entries.move_to_end(key)
            self.hits += 1
            return cached
        self.misses += 1
        template = builder()
        size = self._size(template)
        if size > self.max_bytes // 2:
            self.oversized += 1
            return template
        self._entries[key] = template
        self._sizes[key] = size
        self._bytes += size
        self._evict()
        return template

    def clear(self) -> None:
        self._entries.clear()
        self._sizes.clear()
        self._bytes = 0
        self.hits = self.misses = self.evictions = self.oversized = 0

    def stats(self) -> dict[str, int]:
        return {"entries": self.entries, "bytes": self.total_bytes,
                "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions, "oversized": self.oversized}


def semantic_graph_key(
    case: Case, plan: _Value, *, scope: str, selection_signature: _Freezable = (),
) -> GraphKey:
    """Build the hardware-independent semantic key of one graph template."""
    runtime = case.runtime
    parallel = runtime.parallel
    model = case.model
    quant = model.quant.value if model.quant.present else None
    model_fields: dict[str, Hashable] = {
        "name": model.name, "layers": model.layers,
        "hidden_size": model.hidden_size, "num_heads": model.num_heads,
        "num_kv_heads": model.num_kv_heads, "head_dim": model.head_dim,
        "vocab_size": model.vocab_size, "num_experts": model.num_experts,
        "top_k": model.top_k,
        "quant": quant.name if quant is not None else "",
        "quant_contract": (
            quant.weight_format, quant.activation_format, quant.expert_weight_format,
            quant.kv_dtype, quant.index_dtype, quant.engram_table_format,
            quant.exclusions, quant.category_overrides,
        ) if quant is not None else (),
        "layer_plans": tuple(
            (item.index, item.attention, item.ffn, item.scope,
             item.cache_kind, item.window, item.compress_ratio,
             item.num_experts, item.top_k,
             item.residual_block_size, item.hc_mult, item.hc_lowrank,
             item.hc_sinkhorn_iters, item.index_kpool, item.kv_owner_layer_id,
             item.index_k_owner_layer_id, item.topk_owner_layer_id,
             item.candidate_source_layer_id, item.index_source_layer_id,
             item.native_layer_id, bool(item.engram), bool(item.hyper_connections))
            for item in model.layer_plans),
        "auxiliary": freeze_value(model.auxiliary.value if model.auxiliary.present else None),
    }
    parallel_fields = {
        "dp": parallel.dp, "tp": parallel.tp, "ep": parallel.ep,
        "pp": parallel.pp, "cp": parallel.cp, "pcp": parallel.pcp,
        "linear_sharding": parallel.linear_sharding.to_dict(),
        "redundant_experts_per_rank": parallel.redundant_experts_per_rank,
        "cp_plan": parallel.cp_plan,
        "rank_table": parallel.rank_table.value if parallel.rank_table.present else None,
    }
    features: dict[str, Hashable] = {
        "collective_startup_mode": runtime.collective_startup_mode,
        "matrix_compute_policy": runtime.matrix_compute_policy,
        "recover_ssm": runtime.recover_ssm,
        "prefix_cache_mode": runtime.prefix_cache_mode,
        "prefix_read_mode": runtime.prefix_read_mode,
        "homogeneous_graph_reuse": runtime.homogeneous_graph_reuse,
        "routing": freeze_value(runtime.routing),
        "metadata": freeze_value(runtime.metadata),
        "attention_policy": freeze_value(runtime.attention_policy),
        "lowering_passes": runtime.lowering_passes,
    }
    fields = {
        "schema": "mindie-sim.semantic-graph/1",
        "scope": str(scope),
        "model": model_fields,
        "parallel": parallel_fields,
        "features": features,
        "plan": freeze_value(plan),
        "selection": freeze_value(selection_signature),
    }
    return GraphKey(str(scope), freeze_value(fields), freeze_value(selection_signature))

SCHEMA = "mindie-sim/collective-participant-profile/1"
_PRIMITIVES = MappingProxyType({
    "allgather": "all_gather", "all_gather": "all_gather",
    "reducescatter": "reduce_scatter", "reduce_scatter": "reduce_scatter",
    "alltoall": "all_to_all", "all_to_all": "all_to_all",
    "alltoallv": "all_to_all", "allreduce": "all_reduce",
    "all_reduce": "all_reduce",
})


def _primitive(value: _Value) -> str | None:
    token = str(value or "").strip().lower().replace("-", "_")
    return _PRIMITIVES.get(token)


def _dtype(value: _Value) -> str | None:
    token = str(value or "").strip().lower()
    return {"bfp16": "bf16", "bfloat16": "bf16", "float16": "fp16",
            "fp16": "fp16", "float32": "fp32", "fp32": "fp32",
            "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3",
            "fp8_e5m2": "fp8_e5m2"}.get(token, token or None)


class _ParticipantRank(TypedDict):
    rank_id: int
    role: str


class _ParticipantCall(TypedDict):
    ordinal: int | None
    primitive: str
    native_name: str | None
    group_size: int | None
    dtype: str | None
    ranks: tuple[_ParticipantRank, ...]


class ParticipantProfile(TypedDict):
    schema: str
    source: dict[str, JsonValue]
    calls: tuple[_ParticipantCall, ...]


def _profile_mapping(value: JsonValue | Mapping[str, JsonValue] | None) -> TypeGuard[Mapping[str, JsonValue]]:
    return isinstance(value, Mapping)


def _profile_int(value: JsonValue, error: str) -> int:
    try:
        if not isinstance(value, (str, int, float, bytes, bytearray)):
            raise TypeError
        return int(value)
    except (TypeError, ValueError):
        raise ModelingError(f"{error}:{value}") from None


def _profile_items(value: JsonValue | tuple[()]) -> Iterable[JsonValue]:
    if isinstance(value, (str, list, tuple, dict)):
        return value
    raise TypeError(f"'{type(value).__name__}' object is not iterable")


def _profile_source(value: JsonValue | None) -> dict[str, JsonValue]:
    if not value:
        return {}
    if _profile_mapping(value):
        return dict(value)
    pairs: list[tuple[str, JsonValue]] = []
    for index, key_value in enumerate(_profile_items(value)):
        pair = tuple(_profile_items(key_value))
        if len(pair) != 2:
            raise ValueError(f"dictionary update sequence element #{index} has length {len(pair)}; 2 is required")
        key, item = pair
        if not isinstance(key, str):
            raise TypeError("participant profile source keys must be strings")
        pairs.append((key, item))
    return dict(pairs)


def normalise(value: JsonValue | None) -> ParticipantProfile | None:
    """Validate the optional profile without inventing absent fields."""
    if value is None:
        return None
    if not _profile_mapping(value):
        raise ModelingError("collective_participant_profile_must_be_mapping")
    doc = value.get("participant_profile", value)
    if not _profile_mapping(doc):
        raise ModelingError("collective_participant_profile_must_be_mapping")
    schema = doc.get("schema")
    if schema not in (None, SCHEMA):
        raise ModelingError(f"collective_participant_profile_schema_unknown:{schema}")
    calls: list[_ParticipantCall] = []
    for raw in _profile_items(doc.get("calls") or ()):
        if not _profile_mapping(raw):
            raise ModelingError("collective_participant_profile_call_must_be_mapping")
        primitive = _primitive(raw.get("primitive") or raw.get("collective"))
        if primitive is None:
            raise ModelingError(
                f"collective_participant_profile_primitive_unknown:{raw.get('primitive')}")
        ordinal_value = raw.get("ordinal")
        ordinal = None if ordinal_value is None else _profile_int(
            ordinal_value, "collective_participant_profile_ordinal_invalid")
        group_value = raw.get("group_size")
        group_size = None if group_value is None else _profile_int(
            group_value, "collective_participant_profile_group_invalid")
        ranks: list[_ParticipantRank] = []
        for item in _profile_items(raw.get("ranks") or raw.get("participants") or ()):
            if not _profile_mapping(item):
                raise ModelingError(
                    "collective_participant_profile_rank_must_be_mapping")
            rank_id = item.get("rank_id")
            if rank_id is None:
                raise ModelingError("collective_participant_profile_rank_id_missing")
            rank_id = _profile_int(rank_id, "collective_participant_profile_rank_id_invalid")
            ranks.append({
                "rank_id": rank_id,
                "role": str(item.get("role") or ""),
            })
        calls.append({
            "ordinal": ordinal,
            "primitive": primitive,
            "native_name": (str(raw["native_name"])
                            if raw.get("native_name") is not None else None),
            "group_size": group_size,
            "dtype": _dtype(raw.get("dtype")),
            "ranks": tuple(ranks),
        })
    return {
        "schema": SCHEMA,
        "source": _profile_source(doc.get("source")),
        "calls": tuple(calls),
    }


def select_call(profile: ParticipantProfile | None, *, primitive: JsonValue | None,
                occurrence: int = 0, group_size: int | None = None,
                dtype: JsonValue | None = None) -> dict[str, str | bool | int | list[dict[str, int | str]] | None]:
    """Select one genuine call by primitive and occurrence, never by time."""
    if profile is None:
        return {"resolved": False, "reason": "participant_profile_absent"}
    family = _primitive(primitive)
    if family is None:
        return {"resolved": False, "reason": f"primitive_unknown:{primitive}"}
    matching = [call for call in profile.get("calls", ())
                if call["primitive"] == family]
    if not matching:
        return {"resolved": False, "reason": f"no_source_call_for_primitive:{family}"}
    if occurrence < 0 or occurrence >= len(matching):
        return {"resolved": False,
                "reason": f"source_call_occurrence_out_of_range:{occurrence}:"
                          f"available={len(matching)}"}
    call = matching[occurrence]
    actual_size = call.get("group_size")
    if group_size is not None and actual_size is not None and int(actual_size) != int(group_size):
        return {"resolved": False,
                "reason": f"source_group_size_mismatch:{call['group_size']}!={group_size}"}
    expected = _dtype(dtype)
    if (expected is not None and call.get("dtype") is not None
            and call["dtype"] != expected):
        return {"resolved": False,
                "reason": f"source_dtype_mismatch:{call['dtype']}!={expected}"}
    return {
        "resolved": True,
        "basis": "same_primitive_occurrence",
        "primitive": family,
        "occurrence": occurrence,
        "ordinal": call.get("ordinal"),
        "native_name": call.get("native_name"),
        "group_size": call.get("group_size"),
        "dtype": call.get("dtype"),
        "dtype_basis": ("declared_source" if call.get("dtype") is not None
                        else "underdetermined_source"),
        "ranks": [{"rank_id": item["rank_id"], "role": item["role"]} for item in call.get("ranks", ())],
    }


def _check_positive_geometry(tokens: int, sequences: int, context: int, scope: str) -> None:
    if (any(not isinstance(value, int) or isinstance(value, bool)
            for value in (tokens, sequences, context))
            or min(tokens, sequences) < 1 or context < 0 or scope not in {"body", "model"}):
        raise ValueError("operator_analysis_requires_positive_geometry_and_body_or_model_scope")
