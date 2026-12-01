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
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from mindie_agent.sim.schema.case import Case, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import RequestView

from .execution.capture_barriers import capture_eligibility

TOLERANCE = 1e-12
SHAPE_TRAILING_DIMS = 3
ROWS_DIM = -3
COLS_DIM = -2


def annotate_geometry(ops, *, active_rows, physical_rows):
    """Capture dimensions describe the call, independently of kernel slicing.

    Full capture may pad the call's local rows to a bucket.  A declared matrix
    epilogue whose vector work still describes the active rows is scaled to the
    physical padded rows here, so the typed epilogue identity and its declared
    work stay consistent.  Integer work for the active call is unchanged.
    """
    annotated = []
    for op in ops:
        metadata = {**dict(op.metadata),
                    "graph_active_query_rows": active_rows,
                    "graph_physical_query_rows": physical_rows}
        epilogue = metadata.get("matrix_epilogue")
        shape = tuple(op.local_shape)
        if (isinstance(epilogue, dict) and len(shape) >= SHAPE_TRAILING_DIMS
                and active_rows and physical_rows
                and int(active_rows) != int(physical_rows)):
            operations = float(epilogue.get("operations_per_output", 0.0)
                               or 0.0)
            rows, cols = int(shape[ROWS_DIM]), int(shape[COLS_DIM])
            if operations > 0 and cols > 0:
                active_work = operations * int(active_rows) * cols
                physical_work = operations * int(physical_rows) * cols
                if (math.isclose(float(op.vector_ops), active_work,
                                 rel_tol=TOLERANCE, abs_tol=TOLERANCE)
                        and not math.isclose(float(op.vector_ops), physical_work,
                                             rel_tol=TOLERANCE,
                                             abs_tol=TOLERANCE)):
                    op = replace(op, vector_ops=physical_work)
        annotated.append(replace(op, metadata=tuple(metadata.items())))
    return tuple(annotated)


class GraphPolicy:
    def select(self, views: tuple[RequestView, ...], runtime: Software):
        if (not views or runtime.graph_mode.lower() in {"none", "off", "eager", "disabled"}
                or runtime.deepep_high_throughput):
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
                q_unit = (views[0].q_len if decode and tokens > 0
                          and runtime.kernels.get("lowerings", {}).get("gdn_decode")
                          and not any(view.padding for view in views) else 1)
                sizes = runtime.graph_capture_keys or runtime.graph_buckets
                bucket = min((size for size in sizes if size >= tokens and size % q_unit == 0),
                             default=None)
                if bucket is not None:
                    return bucket, "full"
        if runtime.supports_piecewise_capture and runtime.captured_execution_mode != "FULL_DECODE_ONLY":
            bucket = min((size for size in runtime.piecewise_capture_keys if size >= tokens), default=None)
            if bucket is not None:
                return bucket, "piecewise"
        return None, "none"

    def apply(self, ops, scope, runtime):
        ops = tuple(ops)
        if scope == "none":
            return ops
        split = set(runtime.splitting_ops) if runtime.splitting_ops is not None else {
            "attention", "attention_qk", "attention_pv", "attention_softmax", "attention_merge",
        }
        eligibility = tuple(capture_eligibility(op, scope) for op in ops)
        full_blocked = scope == "full" and any(not item.graph_capturable for item in eligibility)
        segment, last_stage, last_captured = 0, None, False
        result = []
        for op, item in zip(ops, eligibility, strict=True):
            captured = not full_blocked and item.graph_capturable and (
                scope == "full" or (op.family not in split and op.recipe not in split)
            )
            if op.stage != last_stage or captured != last_captured:
                segment += 1
            metadata = {**dict(op.metadata), "graph_captured": captured, "graph_segment": segment}
            if captured and item.requires_mutable_task_update:
                metadata["requires_mutable_task_update"] = True
            result.append(replace(op, metadata=tuple(metadata.items())))
            last_stage, last_captured = op.stage, captured
        return tuple(result)


def _check_geometry(phase, tokens, sequences, context, scope):
    if phase not in {"prefill", "decode"}:
        raise ValueError("operator_analysis_requires_prefill_or_decode")
    _check_positive_geometry(tokens, sequences, context, scope)


def graph_padded_idle(case, phase: str, counts) -> bool:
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
    if runtime.deepep_high_throughput:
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


def freeze_value(value: Any) -> Any:
    """Convert nested metadata into a hashable, deeply immutable projection."""
    if isinstance(value, (str, int, float, bool, bytes, type(None))):
        return value
    if isinstance(value, Mapping):
        return (FREEZE_TAG_MAP, tuple(sorted(
            ((str(key), freeze_value(item)) for key, item in value.items()),
            key=lambda pair: pair[0])))
    if isinstance(value, (list, tuple)):
        return (FREEZE_TAG_LIST, tuple(freeze_value(item) for item in value))
    if isinstance(value, (set, frozenset)):
        return (FREEZE_TAG_SET, tuple(sorted(
            (freeze_value(item) for item in value), key=repr)))
    try:
        hash(value)
        return value
    except TypeError:
        return (FREEZE_TAG_REPR, type(value).__name__, repr(value))


@dataclass(frozen=True)
class GraphKey:
    """Hashable semantic identity of one frontend graph template."""

    scope: str
    signature: tuple
    selection: tuple = ()

    def to_dict(self) -> dict[str, Any]:
        return {"scope": self.scope, "signature": self.signature,
                "selection": self.selection}


@dataclass
class SemanticGraphCache:
    """Bounded caller-owned LRU of immutable semantic graph templates."""

    max_bytes: int = DEFAULT_MAX_BYTES
    max_entries: int = DEFAULT_MAX_ENTRIES
    _entries: OrderedDict = field(default_factory=OrderedDict, repr=False)
    _sizes: dict = field(default_factory=dict, repr=False)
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

    def _size(self, value: Any) -> int:
        frozen = freeze_value(value)
        try:
            return len(json.dumps(frozen, default=repr).encode("utf-8"))
        except (TypeError, ValueError):
            return len(repr(frozen).encode("utf-8"))

    def _evict(self) -> None:
        while (self._entries
               and (len(self._entries) > self.max_entries
                    or self._bytes > self.max_bytes)):
            key, _template = self._entries.popitem(last=False)
            self._bytes -= self._sizes.pop(key, 0)
            self.evictions += 1

    def get_or_build(self, key: GraphKey, builder: Callable[[], Any]) -> Any:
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
    case: Case, plan: Any, *, scope: str, selection_signature: Any = (),
) -> GraphKey:
    """Build the hardware-independent semantic key of one graph template."""
    runtime = case.runtime
    parallel = runtime.parallel
    model = case.model
    quant = model.quant
    signature = freeze_value({
        "schema": "mindie-sim.semantic-graph/1",
        "scope": str(scope),
        "model": {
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
            "auxiliary": freeze_value(model.auxiliary),
        },
        "parallel": {
            "dp": parallel.dp, "tp": parallel.tp, "ep": parallel.ep,
            "pp": parallel.pp, "cp": parallel.cp, "pcp": parallel.pcp,
            "o_proj_tp": parallel.o_proj_tp,
            "linear_proj_tp": parallel.linear_proj_tp,
            "lm_head_tp": parallel.lm_head_tp,
            "redundant_experts_per_rank": parallel.redundant_experts_per_rank,
            "cp_plan": parallel.cp_plan,
            "rank_table": parallel.rank_table,
        },
        "features": {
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
        },
        "plan": freeze_value(plan),
        "selection": freeze_value(selection_signature),
    })
    return GraphKey(str(scope), signature, freeze_value(selection_signature))

SCHEMA = "mindie-sim/collective-participant-profile/1"
_PRIMITIVES = {
    "allgather": "all_gather", "all_gather": "all_gather",
    "reducescatter": "reduce_scatter", "reduce_scatter": "reduce_scatter",
    "alltoall": "all_to_all", "all_to_all": "all_to_all",
    "alltoallv": "all_to_all", "allreduce": "all_reduce",
    "all_reduce": "all_reduce",
}


def _primitive(value: Any) -> str | None:
    token = str(value or "").strip().lower().replace("-", "_")
    return _PRIMITIVES.get(token)


def _dtype(value: Any) -> str | None:
    token = str(value or "").strip().lower()
    return {"bfp16": "bf16", "bfloat16": "bf16", "float16": "fp16",
            "fp16": "fp16", "float32": "fp32", "fp32": "fp32",
            "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3",
            "fp8_e5m2": "fp8_e5m2"}.get(token, token or None)


def normalise(value: Any) -> dict[str, Any] | None:
    """Validate the optional profile without inventing absent fields."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ModelingError("collective_participant_profile_must_be_mapping")
    doc = value.get("participant_profile", value)
    if not isinstance(doc, Mapping):
        raise ModelingError("collective_participant_profile_must_be_mapping")
    schema = doc.get("schema")
    if schema not in (None, SCHEMA):
        raise ModelingError(f"collective_participant_profile_schema_unknown:{schema}")
    calls = []
    for raw in doc.get("calls") or ():
        if not isinstance(raw, Mapping):
            raise ModelingError("collective_participant_profile_call_must_be_mapping")
        primitive = _primitive(raw.get("primitive") or raw.get("collective"))
        if primitive is None:
            raise ModelingError(
                f"collective_participant_profile_primitive_unknown:{raw.get('primitive')}")
        ordinal = raw.get("ordinal")
        if ordinal is not None:
            try:
                ordinal = int(ordinal)
            except (TypeError, ValueError):
                raise ModelingError(
                    f"collective_participant_profile_ordinal_invalid:{ordinal}") from None
        group_size = raw.get("group_size")
        if group_size is not None:
            try:
                group_size = int(group_size)
            except (TypeError, ValueError):
                raise ModelingError(
                    f"collective_participant_profile_group_invalid:{group_size}") from None
        ranks = []
        for item in raw.get("ranks") or raw.get("participants") or ():
            if not isinstance(item, Mapping):
                raise ModelingError(
                    "collective_participant_profile_rank_must_be_mapping")
            rank_id = item.get("rank_id")
            if rank_id is None:
                raise ModelingError("collective_participant_profile_rank_id_missing")
            try:
                rank_id = int(rank_id)
            except (TypeError, ValueError):
                raise ModelingError(
                    f"collective_participant_profile_rank_id_invalid:{rank_id}") from None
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
        "source": dict(doc.get("source") or {}),
        "calls": tuple(calls),
    }


def select_call(profile: Mapping[str, Any] | None, *, primitive: Any,
                occurrence: int = 0, group_size: int | None = None,
                dtype: Any = None) -> dict[str, Any]:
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
    if (group_size is not None and call.get("group_size") is not None
            and int(call["group_size"]) != int(group_size)):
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
        "ranks": [dict(item) for item in call.get("ranks", ())],
    }


def _check_positive_geometry(tokens, sequences, context, scope):
    if (any(not isinstance(value, int) or isinstance(value, bool)
            for value in (tokens, sequences, context))
            or min(tokens, sequences) < 1 or context < 0 or scope not in {"body", "model"}):
        raise ValueError("operator_analysis_requires_positive_geometry_and_body_or_model_scope")
