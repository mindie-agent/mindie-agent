# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model body block lowering, boundary descriptors and padding specs.

[Role] Own layer block lowering, stage boundaries, and body-level graph framing.
[Invariants] Conserves layer ordering and exact token padding contracts.
[Timeouts & Locks] Cache access is synchronized. Graph construction runs outside the lock.
[Side-Effect Policy] Pure computation."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from threading import Lock

from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError

from .frontend.body_spec import (
    _GRAPH_CACHE_LIMIT,
    describe_included_components,
    physical_global_ranks,
)

_RMSNORM_OPS_PER_ELEMENT = 5
_HC_AFFINE_OPS_PER_ELEMENT = 5
_HC_INVERSE_RMS_FINALIZE_OPS = 3
_HC_AFFINE_SCALAR_PARAMETERS = 3
_HC_PROJECTION_ALIGNMENT = 16
_HC_SILU_OPS_PER_ELEMENT = 4
_HC_GATE_MIX_OPS_PER_STREAM = 4
_HC_COMBINE_OPS_PER_ELEMENT = 4
_RESIDUAL_SOFTMAX_OPS_PER_ELEMENT = 5
_FP32_BYTES = 4
FINAL_LAYER = -1

# Qwen4Exp's Ascend HC kernels are not yet in structure_groups' source
# registry; this release consumes the local worktree source directly.
_QWEN4_HC_SOURCE = {
    "repository": "vllm-ascend",
    "base_revision": "175ef4d49c2072f9233619636f0309f4f88b4e2c",
    "source_state": "local_worktree",
    "sha256": "28c6c8c6f26ff6c92023334eaed86d3c8606200dd27a67446cef1d624a0c1f91",
    "path": "vllm_ascend/ops/triton/qwen4_exp/hc.py",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


_GRAPH_CACHE: dict = {}
_GRAPH_CACHE_LOCK = Lock()


def _freeze_key(value):
    if isinstance(value, Mapping):
        return tuple(sorted((k, _freeze_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_key(v) for v in value)
    return value


def _declaration_key(case, geometry):
    if isinstance(case, Mapping):
        payload = json.dumps(case, sort_keys=True, default=repr,
                             ensure_ascii=False)
    else:
        payload = repr(case)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest, _freeze_key(geometry)


def _declared_graphs(case, *, phase, tokens, context, sequences, scope,
                     apply_body_defaults, padded_idle):
    key = _declaration_key(case, {
        "phase": phase, "tokens": tokens, "context": context,
        "sequences": sequences, "scope": scope,
        "defaults": apply_body_defaults, "padded_idle": padded_idle})
    with _GRAPH_CACHE_LOCK:
        cached = _GRAPH_CACHE.get(key)
        if cached is not None:
            return cached
    parsed = parse_case(case)
    from mindie_agent.sim.prediction.operator_analysis import target_graphs
    graphs = target_graphs(
        parsed, phase=phase, tokens=tokens, context=context,
        sequences=sequences, scope=scope,
        apply_body_defaults=apply_body_defaults, padded_idle=padded_idle)
    with _GRAPH_CACHE_LOCK:
        cached = _GRAPH_CACHE.get(key)
        if cached is not None:
            return cached
        while len(_GRAPH_CACHE) >= _GRAPH_CACHE_LIMIT:
            _GRAPH_CACHE.pop(next(iter(_GRAPH_CACHE)))
        _GRAPH_CACHE[key] = (parsed, graphs)
        return parsed, graphs


def body_forward(case, *, phase="decode", tokens=1, context=0, sequences=1,
                 scope="body", recipes=None, primitives=None, event_limit=0, compact=False,
                 padded_idle=False, primitive_table=None):
    if scope not in {"body", "model"}:
        raise ModelingError(f"invalid_forward_scope:{scope}")
    case, graphs = _declared_graphs(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences,
        scope=scope, apply_body_defaults=recipes is None,
        padded_idle=padded_idle)
    if case.model.is_standalone_draft:
        raise ModelingError("draft_requires_target_model:attach_auxiliary_to_target;catalog_inspection_available")
    default_selection = (dict(graphs.default_selection) if recipes is None else
                         {"profile": "explicit_recipe_book_preserved"})
    ext_in = {"analysis_input": 0} if scope == "body" else None
    from mindie_agent.sim.prediction.evaluation import EvaluationContext
    from mindie_agent.sim.prediction.graph_analysis import graph_costs
    from mindie_agent.sim.prediction.operator_analysis import cohort_sequence_counts
    evaluation = (
        EvaluationContext.create(case, recipes, primitives, primitive_table=primitive_table)
        if primitive_table is not None else None
    )
    result = graph_costs(case, graphs, recipes=recipes, primitives=primitives,
                         external_inputs=ext_in,
                         include_submission=False, isolated=False,
                         trace_limit=event_limit, compact=compact,
                         evaluation=evaluation)
    if phase == "denoise_step":
        return {**result, "status": "modeled", "scope": scope}
    counts = cohort_sequence_counts(sequences, tuple(graphs))
    from mindie_agent.sim.prediction.execution.decode_probe import probe_capacity
    capacity = probe_capacity(case, context=context, tokens=tokens,
                              sequences=sequences, phase=phase,
                              padded_idle=padded_idle)
    padded = capacity["padded_query_tokens_by_replica"]
    graph_rows = capacity["graph_query_tokens_by_replica"]
    included = describe_included_components(case, scope=scope)
    active_stages = tuple(sorted({
        int(op.stage) for ops in graphs.values() for op in ops
    })) or None
    p = case.runtime.parallel
    canonical_ranks = all(
        int(die.rank) == idx for idx, die in enumerate(case.machine.dies)
    )
    rank_basis = (
        "dp_replica * tp + tp_rank"
        if int(p.pp) == 1 and int(p.pcp) == 1 and canonical_ranks
        else "machine.dies[((dp_replica * pp + stage) * pcp + pcp_rank) * tp + tp_rank].rank"
    )
    return {
        **result, "schema": "mindie-sim.body-forward/1", "status": "modeled",
        "scope": scope, "body_forward_ms": result["duration_ms"],
        "metric_boundary": (
            "target_body_device_graph" if scope == "body" else "full_model_step_device_graph"
        ),
        "included_components": included,
        "geometry": {"phase": phase, "tokens_per_sequence": tokens,
                     "context_tokens": context, "sequences_per_replica": sequences,
                     "participating_replicas": list(graphs),
                     "sequences_by_replica": counts,
                     "valid_query_tokens_by_replica": {r: tokens * count for r, count in counts.items()},
                     "graph_query_tokens_by_replica": graph_rows,
                     "graph_query_tokens": sum(graph_rows.values()),
                     "padded_query_tokens_by_replica": padded,
                     "physical_global_rank_basis": rank_basis,
                     "physical_global_ranks_by_replica": physical_global_ranks(
                         case.runtime, tuple(graphs),
                         machine=case.machine, stages=active_stages),
                     "padding_basis": "graph_bucket_then_declared_sequence_parallel_padding",
                     "valid_query_tokens": tokens * sum(counts.values()),
                     "padded_query_tokens": sum(padded.values())},
        "routing": case.runtime.routing or {"policy": "probability_moments"},
        "default_mechanisms": default_selection,
        "capacity": capacity,
        "boundary_details": {
            "start": "input hidden states and KV cache ready",
            "end": ("target transformer body output ready on all cohort participants"
                    if scope == "body"
                    else "full model step (embedding, target body, draft if attached, lm_head) ready"),
            "excluded": (["embedding", "final_norm", "lm_head", "draft_generation",
                          "sampling", "host_submission", "scheduler", "pd_handoff",
                          "inter_step_wait"] if scope == "body"
                         else ["sampling", "host_submission", "scheduler", "pd_handoff",
                               "inter_step_wait"]),
            "speculation": "tokens includes every target verification row; acceptance does not scale work",
            "prefix_cache": "context KV is ready; query rows still execute",
            "deployment": "first independent DP cohort; no request admission or capacity guarantee",
        },
    }


def pd_body_forward(raw, **options):
    common = {k: v for k, v in raw.items() if k not in {"pools", "connector"}}
    resolved_scope = str(options.get("scope", "body"))
    pools = {name: body_forward(
        {**common, **raw["pools"][name], "model": raw["model"], "workload": raw["workload"]},
        **options) for name in ("prefill", "decode")}
    from mindie_agent.sim.coverage import combine_coverage
    models = [parse_case({**common, **raw["pools"][name], "model": raw["model"],
                          "workload": raw["workload"]}).model for name in pools]
    return {
        "schema": "mindie-sim.body-forward/1", "status": "modeled", "scope": resolved_scope,
        "deployment": "disaggregated", **combine_coverage(models),
        "metric_boundary": (
            "independent_target_body_device_graph_per_pool" if resolved_scope == "body"
            else "independent_full_model_step_device_graph_per_pool"
        ),
        "included_components": {name: value["included_components"] for name, value in pools.items()},
        "body_forward_ms": {name: value["body_forward_ms"] for name, value in pools.items()},
        "pools": pools,
    }


def _body_prediction_case(case, *, pd_case, resource_fusion):
    if pd_case:
        pools = {}
        for name, pool in case["pools"].items():
            runtime = pool.get("runtime", case.get("runtime", {}))
            metadata = {**dict(runtime.get("metadata") or {}), "deployment_role": f"pd_{name}",
                        "resource_fusion": resource_fusion}
            pools[name] = {**pool, "runtime": {**runtime, "metadata": metadata}}
        return {**case, "pools": pools}
    if resource_fusion:
        return case
    case = parse_case(case)
    runtime = case.runtime
    metadata = {**dict(runtime.metadata), "resource_fusion": False}
    return replace(case, runtime=replace(runtime, metadata=tuple(metadata.items())))


def predict_body(case, *, scope, phase, tokens, context, sequences, primitives, recipes,
                 lower, event_limit, primitive_table, resource_fusion):
    if lower is not None:
        raise ModelingError("body_scope_uses_target_frontend_not_custom_serving_lowerer")
    from collections.abc import Mapping

    pd_case = isinstance(case, Mapping) and "pools" in case
    probe = pd_body_forward if pd_case else body_forward
    case = _body_prediction_case(case, pd_case=pd_case, resource_fusion=resource_fusion)
    return probe(case, phase=phase or "decode", tokens=1 if tokens is None else tokens,
                 context=0 if context is None else context, sequences=1 if sequences is None else sequences,
                 scope="model" if scope == "model" else "body", primitives=primitives,
                 recipes=recipes, event_limit=event_limit, primitive_table=primitive_table)
